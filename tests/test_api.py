import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("support_api.db.DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("RAG_SERVICE_URL", raising=False)
    from support_api.main import app

    with TestClient(app) as c:
        yield c


def test_classify_returns_category_and_confidence(client):
    r = client.post("/classify", json={"subject": "", "body": "Can I ship lithium batteries?"})
    body = r.json()
    assert body["category"] == "shipping_rules"
    assert 0 < body["category_confidence"] <= 1
    assert body["urgency"] in {"normal", "high"}


def test_order_lookup_and_not_found(client):
    assert client.get("/orders/pp-118842").json()["status"] == "out_for_delivery"
    assert client.get("/orders/PP-000000").json()["error"] == "order_not_found"


def test_kb_search_local_fallback(client):
    r = client.post("/kb/search", json={"query": "my parcel is stuck in customs"}).json()
    assert r["backend"] == "local"
    assert "customs" in r["answer"].lower()


def test_ticket_review_flow_without_n8n(client):
    t = client.post(
        "/tickets",
        json={
            "body": "where is it",
            "category": "complaint",
            "urgency": "high",
            "confidence": 0.9,
            "draft_reply": "Hello",
            "status": "needs_review",
            "reason": "complaint",
        },
    ).json()
    assert client.get("/review").text.count("Approve") == 1
    r = client.post(
        f"/tickets/{t['id']}/decision",
        data={"decision": "approve", "reply": "Hi!"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert client.get(f"/tickets/{t['id']}").json()["status"] == "approved"


def _tools():
    def fn(name, arg):
        return {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {"type": "object", "properties": {arg: {"type": "string"}}},
            },
        }

    return [fn("search_knowledge_base", "query"), fn("lookup_order", "order_id")]


def test_mock_llm_runs_a_tool_loop(client):
    user = {"role": "user", "content": "Email: where is PP-118842?"}
    first = client.post(
        "/mock-llm/v1/chat/completions", json={"model": "m", "messages": [user], "tools": _tools()}
    ).json()
    calls = first["choices"][0]["message"]["tool_calls"]
    assert {c["function"]["name"] for c in calls} == {"search_knowledge_base", "lookup_order"}
    assert json.loads(calls[1]["function"]["arguments"]) == {"order_id": "PP-118842"}

    order = client.get("/orders/PP-118842").json()
    msgs = [
        user,
        first["choices"][0]["message"],
        {"role": "tool", "tool_call_id": calls[1]["id"], "content": json.dumps(order)},
    ]
    final = client.post(
        "/mock-llm/v1/chat/completions", json={"model": "m", "messages": msgs, "tools": _tools()}
    ).json()
    text = final["choices"][0]["message"]["content"]
    assert "PP-118842 is out for delivery today" in text


def test_mock_llm_streaming(client):
    r = client.post(
        "/mock-llm/v1/chat/completions",
        json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.text.strip().endswith("data: [DONE]")
