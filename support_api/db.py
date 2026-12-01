"""SQLite storage: demo orders, tickets and an event log.

SQLite keeps the demo dependency-free; the queries are plain SQL so swapping to Postgres
only changes the connection.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

DB_PATH = os.environ.get("SUPPORT_DB_PATH", "support.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, customer TEXT, status TEXT, last_location TEXT,
    eta TEXT, destination_country TEXT
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, sender TEXT, subject TEXT,
    body TEXT, category TEXT, urgency TEXT, confidence REAL, draft_reply TEXT,
    status TEXT, reason TEXT, resume_url TEXT, final_reply TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, payload TEXT
);
"""

SEED_ORDERS = [
    ("PP-204518", "Anna Becker", "label_created", "Leipzig hub", "2026-12-04", "DE"),
    ("PP-771203", "Jonas Weber", "in_transit", "Cologne hub", "2026-12-03", "DE"),
    ("PP-339120", "Priya Nair", "in_transit", "Frankfurt hub", "2026-12-02", "DE"),
    ("PP-118842", "Mehmet Kaya", "out_for_delivery", "Bonn depot", "2026-12-01", "DE"),
    ("PP-650077", "Sofia Rossi", "held_at_hub", "Hannover hub", "unknown", "DE"),
    ("PP-990312", "Lukas Meyer", "customs_hold", "Basel border office", "unknown", "CH"),
    ("PP-128834", "Lea Schmidt", "customs_hold", "Zurich customs", "unknown", "CH"),
    ("PP-905532", "Tom Fischer", "delivered", "Bonn", "2026-11-29", "DE"),
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?,?)", SEED_ORDERS)


def get_order(order_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    return dict(row) if row else None


def create_ticket(data: dict[str, Any]) -> dict[str, Any]:
    cols = [
        "sender",
        "subject",
        "body",
        "category",
        "urgency",
        "confidence",
        "draft_reply",
        "status",
        "reason",
        "resume_url",
    ]
    with connect() as conn:
        cur = conn.execute(
            f"INSERT INTO tickets (created_at, {', '.join(cols)}) "
            f"VALUES (?, {', '.join('?' for _ in cols)})",
            [_now(), *[data.get(c) for c in cols]],
        )
        ticket_id = cur.lastrowid
    return get_ticket(ticket_id)  # type: ignore[arg-type,return-value]


def get_ticket(ticket_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row) if row else None


def list_tickets(status: str | None = None) -> list[dict[str, Any]]:
    query, args = "SELECT * FROM tickets", ()
    if status:
        query, args = query + " WHERE status = ?", (status,)
    with connect() as conn:
        rows = conn.execute(query + " ORDER BY id DESC", args).fetchall()
    return [dict(r) for r in rows]


def update_ticket(ticket_id: int, **fields: Any) -> dict[str, Any] | None:
    if fields:
        sets = ", ".join(f"{k} = ?" for k in fields)
        with connect() as conn:
            conn.execute(f"UPDATE tickets SET {sets} WHERE id = ?", [*fields.values(), ticket_id])
    return get_ticket(ticket_id)


def log_event(kind: str, payload: dict[str, Any]) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO events (created_at, kind, payload) VALUES (?, ?, ?)",
            (_now(), kind, json.dumps(payload)),
        )


def list_events(kind: str | None = None) -> list[dict[str, Any]]:
    query, args = "SELECT * FROM events", ()
    if kind:
        query, args = query + " WHERE kind = ?", (kind,)
    with connect() as conn:
        rows = conn.execute(query + " ORDER BY id DESC LIMIT 200", args).fetchall()
    return [{**dict(r), "payload": json.loads(r["payload"])} for r in rows]
