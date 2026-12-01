"""Deterministic, OpenAI-compatible mock model for offline demos and CI.

It imitates a tool-calling LLM well enough to exercise the real n8n AI Agent loop:
1st call  -> asks for tools (search_knowledge_base, plus lookup_order if an order ID is present)
2nd call  -> writes a reply from the tool results

Point n8n's OpenAI credential at http://<support-api>/mock-llm/v1 to use it. With a real API key
and base URL the same workflow runs against a real model unchanged.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Iterator
from typing import Any

ORDER_RE = re.compile(r"PP-\d{6}")

STATUS_TEXT = {
    "label_created": "has been registered but not yet handed to us",
    "in_transit": "is in transit between our hubs",
    "out_for_delivery": "is out for delivery today",
    "held_at_hub": "is currently held at {loc} and our team is checking why",
    "customs_hold": "is held by customs at {loc} until the documents are cleared",
    "delivered": "was marked as delivered",
}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _tool_names(body: dict) -> list[str]:
    return [t.get("function", {}).get("name", "") for t in body.get("tools") or []]


def _tool_args(body: dict, name: str) -> list[str]:
    for tool in body.get("tools") or []:
        fn = tool.get("function", {})
        if fn.get("name") == name:
            return list(fn.get("parameters", {}).get("properties", {}).keys())
    return []


def _plan_tool_calls(body: dict, user_text: str) -> list[dict]:
    names = _tool_names(body)
    calls = []
    for name in names:
        args = _tool_args(body, name)
        if "knowledge" in name and args:
            question = user_text.split("Email:", 1)[-1].strip()[:400]
            calls.append((name, {args[0]: question}))
        elif "order" in name and args:
            match = ORDER_RE.search(user_text)
            if match:
                calls.append((name, {args[0]: match.group(0)}))
    return [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": n, "arguments": json.dumps(a)},
        }
        for n, a in calls
    ]


def _parse_tool_output(content: str) -> Any:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return content
    if isinstance(data, list) and data and isinstance(data[0], dict):  # n8n wraps items
        data = data[0].get("response", data[0])
    if isinstance(data, dict) and isinstance(data.get("response"), str):
        try:
            return json.loads(data["response"])
        except ValueError:
            return data
    return data


def _write_reply(messages: list[dict]) -> str:
    order, kb = None, None
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        data = _parse_tool_output(_text(msg.get("content")))
        if isinstance(data, dict) and "order_id" in data:
            order = data
        elif isinstance(data, dict) and "answer" in data:
            kb = data
        elif isinstance(data, dict) and data.get("error") == "order_not_found":
            order = {"not_found": True}
    parts = ["Hello,", "", "thank you for contacting ParcelPoint support."]
    if order and order.get("not_found"):
        parts.append("I could not find that order number in our system. [ESCALATE]")
    elif order:
        status = STATUS_TEXT.get(order.get("status", ""), "has the status {s}").format(
            loc=order.get("last_location", "a hub"), s=order.get("status")
        )
        eta = order.get("eta")
        eta_text = f" The expected delivery date is {eta}." if eta and eta != "unknown" else ""
        parts.append(f"Your parcel {order['order_id']} {status}.{eta_text}")
    if kb:
        parts.append(kb["answer"])
    if not order and not kb:
        parts.append("I could not find enough information to answer this. [ESCALATE]")
    parts += ["", "Best regards,", "ParcelPoint Support"]
    return "\n".join(parts)


def _completion(body: dict, message: dict, finish: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "mock-support-model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def respond(body: dict) -> dict:
    messages = body.get("messages", [])
    has_tool_results = any(m.get("role") == "tool" for m in messages)
    user_text = " ".join(_text(m.get("content")) for m in messages if m.get("role") == "user")
    if not has_tool_results and body.get("tools"):
        calls = _plan_tool_calls(body, user_text)
        if calls:
            msg = {"role": "assistant", "content": None, "tool_calls": calls}
            return _completion(body, msg, "tool_calls")
    reply = _write_reply(messages)
    return _completion(body, {"role": "assistant", "content": reply}, "stop")


def stream(completion: dict) -> Iterator[str]:
    """Re-emit a completion as OpenAI-style server-sent events."""
    base = {k: completion[k] for k in ("id", "created", "model")}
    msg = completion["choices"][0]["message"]
    delta: dict[str, Any] = {"role": "assistant"}
    if msg.get("tool_calls"):
        delta["tool_calls"] = [{**c, "index": i} for i, c in enumerate(msg["tool_calls"])]
    else:
        delta["content"] = msg.get("content") or ""
    chunks = [
        {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": completion["choices"][0]["finish_reason"],
                }
            ],
            "usage": completion["usage"],
        },
    ]
    for chunk in chunks:
        yield "data: " + json.dumps({**base, "object": "chat.completion.chunk", **chunk}) + "\n\n"
    yield "data: [DONE]\n\n"
