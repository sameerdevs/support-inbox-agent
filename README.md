# Support Inbox Agent (n8n + AI agent + classical NLP)

[![CI](https://github.com/sameerdevs/support-inbox-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sameerdevs/support-inbox-agent/actions/workflows/ci.yml)

An **n8n workflow that triages, answers and escalates customer support emails** for a fictional parcel company, ParcelPoint. It combines:

- a **classical NLP model** (scikit-learn TF-IDF + logistic regression) that predicts category and urgency,
- an **n8n AI Agent** that decides which **tools** to call: an order lookup and a knowledge base backed by a separate [RAG service](https://github.com/sameerdevs/rag-ops-service),
- **human-in-the-loop review**: risky emails pause the n8n execution until a person approves, edits or rejects the draft,
- **audit logging and an error workflow**, so failures raise alerts instead of disappearing.

Everything runs locally without API keys: an offline, OpenAI-compatible mock model plays the LLM in demos and CI. Swap in a real OpenAI or Gemini credential and the same workflow runs against a real model.

## How it works

```
POST /webhook/support-email  {from, subject, body}        (or swap in a Gmail / IMAP trigger)
        │
        ▼
 1. Classify ─────────► support-api /classify   scikit-learn: category, urgency, confidence
        │
        ▼
 2. AI Agent (n8n) ───► tool: lookup_order          → support-api /orders/{id}
        │               tool: search_knowledge_base → support-api /kb/search → rag-ops-service
        ▼
 3. Route (rules, not vibes)
        ├── auto-reply:   known category, normal urgency, confidence ≥ 0.6, agent did not escalate
        └── human review: complaint, high urgency, low confidence, or agent wrote [ESCALATE]
                 │
                 ▼  ticket saved with the n8n resume URL; execution pauses (Wait node)
             /review page: Approve / edit / Reject  → resumes n8n → reply sent, ticket closed
        │
        ▼
 4. Log every decision ─► support-api /events     (+ error workflow → /alerts)
```

Why the routing decision is rule-based: the LLM drafts replies, but **whether a reply goes out without a human is decided by explicit, testable rules** (classifier confidence, category, urgency, agent escalation flag). That keeps the risky decision auditable.


### The n8n workflow

```mermaid
flowchart LR
  A[Incoming email<br/>Webhook] --> B[Normalize email]
  B --> C[Classify<br/>scikit-learn API]
  C --> D[Combine]
  D --> E{{Support agent<br/>AI Agent}}
  M[Chat model] -.-> E
  T1[lookup_order<br/>HTTP tool] -.-> E
  T2[search_knowledge_base<br/>HTTP tool] -.-> E
  E --> F[Decide route<br/>rules]
  F --> G{Needs human<br/>review?}
  G -- no --> H[Save ticket] --> I[Log] --> J[Respond:<br/>auto reply]
  G -- yes --> K[Create review ticket<br/>+ resume URL] --> L[Log] --> N[Respond:<br/>queued] --> W[[Wait for<br/>human decision]]
  W --> O{Approved?}
  O -- yes --> P[Send reply]
  O -- no --> Q[Log rejection]
```

A separate **error workflow** (Error Trigger → alert) catches any failed execution and records the workflow, failed node, error message and a link to the execution.

## Components

| Path | What it is |
|---|---|
| `n8n/workflows/support-inbox-agent.json` | Main workflow: webhook → classify → AI Agent with 2 tools → route → auto-reply or human review (Wait node) → log |
| `n8n/workflows/error-handler.json` | Error workflow: any failed execution posts an alert |
| `support_api/` | FastAPI tools service: `/classify`, `/orders/{id}`, `/kb/search`, `/tickets`, `/review`, `/events`, offline `/mock-llm/v1` |
| `classifier/train.py` | Trains the category and urgency models, writes `models/metrics.json` |
| `data/` | Synthetic training set (720 emails from varied templates) and **30 hand-written test emails** |
| `scripts/e2e.py` | End-to-end test against running n8n: auto-reply path, human approval path, audit log |

## Classifier results

Trained on synthetic data and evaluated on separately hand-written emails (no shared templates):

| Metric | Score |
|---|---|
| Category accuracy (6 classes) | **86.7%** |
| Urgency accuracy | **93.3%** |

The weakest class is `customs_documents` (recall 0.4): real customers describe customs problems in ways the templates don't cover. That is exactly why low-confidence predictions are routed to a human instead of auto-replied, and why the next step would be training on real labelled tickets.

## Run it locally

**Everything at once** (n8n + tools API + rag-ops-service, offline mock model):

```bash
docker compose up --build
# n8n editor: http://localhost:5678   review queue: http://localhost:8000/review
uv run python scripts/e2e.py          # sends sample emails through the workflow
```

**Without Docker:**

```bash
# 1. Tools API (the trained model is committed in models/)
uv sync
uv run uvicorn support_api.main:app --port 8000

# 2. n8n (second terminal)
export N8N_BLOCK_ENV_ACCESS_IN_NODE=false SUPPORT_API_URL=http://127.0.0.1:8000 SUPPORT_API_PUBLIC_URL=http://localhost:8000
npx n8n@2.49.9 import:credentials --input=n8n/credentials.mock.json
npx n8n@2.49.9 import:workflow --separate --input=n8n/workflows
npx n8n@2.49.9 publish:workflow --id=SupportInboxMain
npx n8n@2.49.9 publish:workflow --id=SupportInboxErrs
npx n8n@2.49.9 start

# 3. Send emails through it
uv run python scripts/e2e.py
```

Example response for a tracking question (auto-replied, both tools used):

```json
{"route": "auto_reply", "category": "tracking_status", "confidence": 0.984, "urgency": "normal",
 "reply": "Hello, ... Your parcel PP-118842 is out for delivery today. The expected delivery date is 2026-12-01. ..."}
```

And for an angry complaint (paused until a human approves it on the review page):

```json
{"route": "human_review", "ticket_id": 3, "category": "complaint", "confidence": 0.988,
 "urgency": "high", "reason": "complaint, high urgency", "review_url": "http://localhost:8000/review"}
```

### Use a real model

In n8n, open the **OpenAI** credential and replace the base URL `http://localhost:8000/mock-llm/v1` with `https://api.openai.com/v1` and your API key (or switch the chat model node to Google Gemini). Nothing else changes.

### Use real email

Replace the Webhook trigger with n8n's **Gmail Trigger** or **Email Trigger (IMAP)** and the final "Send reply" step with **Gmail** / **Send Email (SMTP)**. The rest of the workflow stays the same.

## Tests

```bash
uv run pytest -q                 # API, classifier, mock LLM tool loop
uv run python classifier/train.py
uv run python scripts/e2e.py     # with n8n running
```

CI runs lint and unit tests, retrains the classifier and fails if accuracy on the hand-written test set drops, then starts the full stack with Docker Compose and runs the end-to-end test against the real n8n workflow: auto-reply, human approval resuming the paused execution, audit log and the error-workflow alert (11 checks).
