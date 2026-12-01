"""Knowledge-base search.

If RAG_SERVICE_URL is set, questions go to rag-ops-service (github.com/sameerdevs/rag-ops-service),
a separate RAG service with its own vector store, tracing and evals. Otherwise a small built-in
keyword search is used so the demo runs standalone.
"""

from __future__ import annotations

import os
import re

import httpx

LOCAL_KB = {
    "tracking": "In transit means the parcel has left the origin facility and is moving between "
    "hubs. Out for delivery means it is on the courier's vehicle and should arrive the same day.",
    "customs": "Shipments are held in customs clearance until customs releases them. Missing or "
    "incorrect documents, such as the commercial invoice or HS code, are the most common cause.",
    "returns": "Return labels can be printed online. Refunds are issued within 5 business days "
    "after the returned parcel is scanned at our warehouse.",
    "delivery": "If a delivery attempt fails, you can reschedule delivery or choose a pickup "
    "location. Damaged or missing items must be reported within 7 days with photos.",
    "dangerous": "Lithium batteries, flammable liquids and aerosols are dangerous goods. Air "
    "transport follows the IATA Dangerous Goods Regulations; batteries must be labelled.",
}


def _local_search(query: str) -> dict:
    words = set(re.findall(r"[a-z]+", query.lower()))
    best = max(LOCAL_KB, key=lambda k: sum(w.startswith(k[:5]) or k in w for w in words))
    return {"answer": LOCAL_KB[best], "sources": [f"local:{best}"], "backend": "local"}


def search(query: str) -> dict:
    url = os.environ.get("RAG_SERVICE_URL")
    if not url:
        return _local_search(query)
    try:
        resp = httpx.post(f"{url.rstrip('/')}/ask", json={"question": query[:2000]}, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        return {
            "answer": data["answer"],
            "sources": [s["doc_id"] for s in data.get("sources", [])],
            "backend": "rag-ops-service",
        }
    except (httpx.HTTPError, KeyError, ValueError):
        # Degrade gracefully: the agent still gets an answer if the RAG service is down.
        result = _local_search(query)
        result["backend"] = "local-fallback"
        return result
