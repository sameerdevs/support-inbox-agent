"""FastAPI tools service used by the n8n workflow.

Endpoints
- POST /classify             scikit-learn category + urgency model
- GET  /orders/{order_id}    order lookup (agent tool)
- POST /kb/search            knowledge-base answer via rag-ops-service (agent tool)
- POST /tickets              create a ticket (auto-replied or waiting for human review)
- GET  /review               human-in-the-loop page: approve / edit / reject drafts
- POST /events, /alerts      audit log and error alerts from n8n
- POST /mock-llm/v1/chat/completions   offline OpenAI-compatible model for demos and CI
"""

from __future__ import annotations

import html
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from support_api import db, knowledge, mock_llm
from support_api.classifier import classify


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Support Inbox Agent - tools API", version="0.1.0", lifespan=lifespan)


class Email(BaseModel):
    subject: str = ""
    body: str = Field(min_length=1)


class KBQuery(BaseModel):
    query: str = Field(min_length=1)


class TicketIn(BaseModel):
    sender: str = ""
    subject: str = ""
    body: str
    category: str
    urgency: str
    confidence: float
    draft_reply: str
    status: str = Field(pattern="^(auto_replied|needs_review)$")
    reason: str = ""
    resume_url: str | None = None


class Event(BaseModel):
    kind: str = "event"
    payload: dict = {}


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/classify")
def classify_email(email: Email) -> dict:
    return classify(f"{email.subject}\n{email.body}".strip())


@app.get("/orders/{order_id}")
def get_order(order_id: str) -> dict:
    order = db.get_order(order_id.strip().upper())
    if not order:
        # 200 with an explicit error lets the agent reason about it instead of failing the tool.
        return {"error": "order_not_found", "order_id": order_id}
    return order


@app.post("/kb/search")
def kb_search(q: KBQuery) -> dict:
    return knowledge.search(q.query)


@app.post("/tickets")
def create_ticket(ticket: TicketIn) -> dict:
    return db.create_ticket(ticket.model_dump())


@app.get("/tickets")
def list_tickets(status: str | None = None) -> list[dict]:
    return db.list_tickets(status)


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: int) -> dict:
    ticket = db.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(404, "ticket not found")
    return ticket


@app.post("/tickets/{ticket_id}/decision")
def decide(ticket_id: int, decision: str = Form(...), reply: str = Form("")) -> RedirectResponse:
    """Human decision from the review page: resumes the paused n8n execution."""
    ticket = db.get_ticket(ticket_id)
    if not ticket or ticket["status"] != "needs_review":
        raise HTTPException(409, "ticket is not waiting for review")
    if decision not in {"approve", "reject"}:
        raise HTTPException(422, "decision must be approve or reject")
    final = reply.strip() or ticket["draft_reply"]
    if ticket["resume_url"]:
        httpx.post(
            ticket["resume_url"],
            json={"ticket_id": ticket_id, "decision": decision, "reply": final},
            timeout=15,
        ).raise_for_status()
    db.update_ticket(
        ticket_id,
        status="approved" if decision == "approve" else "rejected",
        final_reply=final if decision == "approve" else None,
    )
    return RedirectResponse("/review", status_code=303)


@app.post("/tickets/{ticket_id}/sent")
def mark_sent(ticket_id: int, event: Event) -> dict:
    ticket = db.update_ticket(ticket_id, status="sent", final_reply=event.payload.get("reply"))
    if not ticket:
        raise HTTPException(404, "ticket not found")
    return ticket


@app.post("/events")
def add_event(event: Event) -> dict:
    db.log_event(event.kind, event.payload)
    return {"ok": True}


@app.post("/alerts")
def add_alert(event: Event) -> dict:
    db.log_event("alert", event.payload)
    return {"ok": True}


@app.get("/events")
def get_events(kind: str | None = None) -> list[dict]:
    return db.list_events(kind)


@app.get("/review", response_class=HTMLResponse)
def review_page() -> str:
    rows = []
    for t in db.list_tickets("needs_review"):
        e = {k: html.escape(str(v or "")) for k, v in t.items()}
        rows.append(f"""
        <section>
          <h3>#{e["id"]} · {e["subject"] or "(no subject)"}</h3>
          <p class="meta">{e["sender"]} · <b>{e["category"]}</b> ({e["confidence"]}) ·
             urgency <b>{e["urgency"]}</b> · reason: {e["reason"]}</p>
          <blockquote>{e["body"]}</blockquote>
          <form method="post" action="/tickets/{e["id"]}/decision">
            <textarea name="reply" rows="7">{e["draft_reply"]}</textarea>
            <button name="decision" value="approve">Approve &amp; send</button>
            <button name="decision" value="reject" class="secondary">Reject</button>
          </form>
        </section>""")
    body = "".join(rows) or "<p>No emails are waiting for review.</p>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Review queue</title>
    <style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem}}
    section{{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}}
    .meta{{color:#555;font-size:.9rem}} blockquote{{background:#f5f5f5;padding:.6rem;margin:0}}
    textarea{{width:100%;margin:.6rem 0;font:inherit}} button{{padding:.5rem 1rem;margin-right:.5rem}}
    .secondary{{background:#eee}}</style></head>
    <body><h1>Support review queue</h1>{body}</body></html>"""


@app.post("/mock-llm/v1/chat/completions")
async def mock_chat(request: Request):
    body = await request.json()
    completion = mock_llm.respond(body)
    if body.get("stream"):
        return StreamingResponse(mock_llm.stream(completion), media_type="text/event-stream")
    return completion


@app.get("/mock-llm/v1/models")
def mock_models() -> dict:
    return {"object": "list", "data": [{"id": "mock-support-model", "object": "model"}]}
