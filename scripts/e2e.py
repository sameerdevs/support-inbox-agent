"""End-to-end test: send sample emails through the running n8n workflow and check each path.

Requires n8n (with both workflows imported and active) and the support API to be running.
    uv run python scripts/e2e.py --n8n http://localhost:5678 --api http://localhost:8000

Checks
1. A simple tracking question is answered automatically using the order lookup tool.
2. An angry complaint is paused for human review; approving it in the review queue resumes
   the n8n execution, which sends the reply and marks the ticket as sent.
3. Every email is written to the audit log.
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

AUTO = {
    "from": "mehmet@example.com",
    "subject": "Where is my parcel?",
    "body": "Hi, can you tell me the current status of shipment PP-118842? Thanks, Mehmet",
}
ESCALATE = {
    "from": "lea@example.com",
    "subject": "Unacceptable",
    "body": "This is the THIRD time my delivery PP-650077 is late. I want to speak to a manager!",
}


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


def wait_for_ticket(api: str, ticket_id: int, status: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        ticket = httpx.get(f"{api}/tickets/{ticket_id}").json()
        if ticket["status"] == status:
            return ticket
        time.sleep(1)
    return ticket


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n8n", default="http://localhost:5678")
    p.add_argument("--api", default="http://localhost:8000")
    a = p.parse_args()
    hook = f"{a.n8n}/webhook/support-email"

    r = httpx.post(hook, json=AUTO, timeout=120)
    check(r.status_code == 200, f"auto path responded 200 ({r.status_code})")
    res = r.json()
    print("   ", res)
    check(res.get("route") == "auto_reply", "tracking question was auto-replied")
    check(res.get("category") == "tracking_status", "classified as tracking_status")
    check("out for delivery" in res.get("reply", ""), "reply uses the order lookup tool result")

    r = httpx.post(hook, json=ESCALATE, timeout=120)
    check(r.status_code == 200, f"escalation path responded 200 ({r.status_code})")
    res = r.json()
    print("   ", res)
    check(res.get("route") == "human_review", "complaint was sent to human review")
    ticket_id = int(res["ticket_id"])
    ticket = httpx.get(f"{a.api}/tickets/{ticket_id}").json()
    check(ticket["status"] == "needs_review", "ticket is waiting in the review queue")
    check(bool(ticket["resume_url"]), "ticket stores the n8n resume URL")

    httpx.post(
        f"{a.api}/tickets/{ticket_id}/decision",
        data={"decision": "approve", "reply": "Dear Lea, we are very sorry..."},
    )
    ticket = wait_for_ticket(a.api, ticket_id, "sent")
    check(ticket["status"] == "sent", "approval resumed n8n and the reply was sent")

    events = httpx.get(f"{a.api}/events", params={"kind": "email_processed"}).json()
    check(len(events) >= 2, f"audit log has {len(events)} processed emails")

    before = len(httpx.get(f"{a.api}/events", params={"kind": "alert"}).json())
    httpx.post(hook, json={"from": "x@example.com", "subject": "empty", "body": ""}, timeout=60)
    alerts: list = []
    for _ in range(15):
        alerts = httpx.get(f"{a.api}/events", params={"kind": "alert"}).json()
        if len(alerts) > before:
            break
        time.sleep(1)
    check(len(alerts) > before, "a failing email triggered the error workflow alert")
    print("   ", alerts[0]["payload"] if alerts else None)
    print("All end-to-end checks passed.")


if __name__ == "__main__":
    main()
