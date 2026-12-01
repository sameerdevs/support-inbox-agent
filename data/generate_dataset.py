"""Generate a synthetic, labelled training set of parcel-company support emails.

Real support data is private, so the training set is generated from varied templates
(different phrasings, greetings, typos, order IDs, noise). The model is then evaluated on
`data/test_emails.csv`, a separate set of hand-written emails that share no templates with
the training data, so the reported accuracy is not just memorised templates.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

random.seed(42)

GREETINGS = ["Hi", "Hello", "Dear support team", "Hey", "Good morning", "Hi there", ""]
SIGN_OFFS = ["Thanks", "Best regards", "Cheers", "Kind regards", "Thank you", "Regards", ""]
NAMES = ["Anna", "Jonas", "Priya", "Mehmet", "Sofia", "Lukas", "Fatima", "Tom", "Chen", "Lea"]


def order_id() -> str:
    return f"PP-{random.randint(100000, 999999)}"


TEMPLATES: dict[str, list[str]] = {
    "tracking_status": [
        "where is my parcel {oid}? the tracking hasn't updated in {n} days",
        "Can you tell me the current status of shipment {oid}?",
        "my package {oid} says in transit since {day}, when will it arrive",
        "I'd like to know when order {oid} will be delivered",
        "tracking number {oid} shows no new events, is it lost?",
        "Could you check where my delivery is? Order {oid}",
        "what does 'out for delivery' mean for {oid}, it's been all day",
        "Is there an estimated delivery date for {oid}?",
        "parcel {oid} still at the hub, any update on the delivery?",
    ],
    "delivery_problem": [
        "my parcel {oid} arrived damaged, the box was crushed and the item is broken",
        "The courier marked {oid} as delivered but I never received anything",
        "package {oid} was delivered to the wrong address",
        "I missed the delivery for {oid}, how can I reschedule it?",
        "Parts of my order {oid} are missing from the box",
        "the driver left {oid} outside in the rain and it's soaked",
        "Can I change the delivery address for {oid} before it arrives?",
        "delivery attempt failed for {oid} although I was home",
        "Can I pick up {oid} at a pickup location instead?",
    ],
    "customs_documents": [
        "my shipment {oid} is stuck in customs clearance, what documents do you need?",
        "Do I need a commercial invoice to ship goods to Switzerland?",
        "customs is asking for an HS code for {oid}, where do I find it?",
        "What paperwork is required for international shipments outside the EU?",
        "who pays the import duties on {oid}? I got a bill from customs",
        "Do documents like contracts need a customs invoice?",
        "{oid} is held at the border, they say the invoice is incorrect",
        "how do incoterms like DDP affect who pays duties?",
    ],
    "returns_refunds": [
        "I want to return order {oid}, how do I get a return label?",
        "When will I get my refund for the returned parcel {oid}?",
        "how do I send back {oid}? It's the wrong size",
        "I returned {oid} two weeks ago and still no refund",
        "Can I print a return label online for {oid}?",
        "Please cancel {oid} and refund my shipping fee",
        "what is your return policy for damaged items?",
        "I'd like my money back for the late delivery of {oid}",
    ],
    "shipping_rules": [
        "Can I ship lithium batteries with your service?",
        "Is it allowed to send perfume or aerosols by air?",
        "What is the maximum weight for a parcel to Germany?",
        "Can I send a laptop with its battery inside to the US?",
        "which items count as dangerous goods?",
        "how should I label a package containing batteries?",
        "Do you ship flammable liquids like paint?",
        "what are the size limits for international parcels?",
    ],
    "complaint": [
        "This is the THIRD time my delivery {oid} is late. Absolutely unacceptable!",
        "I am extremely disappointed with your service, nobody answers my emails",
        "your customer service is terrible, I want to speak to a manager about {oid}",
        "I have been waiting {n} weeks, this is a scandal and I will leave a bad review",
        "Worst delivery company ever. {oid} lost again and no one cares",
        "I'm furious, the courier was rude and threw my parcel {oid}",
        "I will report you to consumer protection if {oid} is not resolved today",
    ],
}

# Phrases that raise urgency regardless of category.
URGENT_PHRASES = [
    "it is urgent",
    "URGENT:",
    "I need it by tomorrow",
    "this is medication",
    "asap please",
    "it's for a funeral on Friday",
    "time-critical",
    "please help immediately",
]
DAYS = ["Monday", "Tuesday", "last week", "Friday", "the 3rd", "yesterday"]


def typo(text: str) -> str:
    if len(text) < 20 or random.random() > 0.25:
        return text
    i = random.randint(5, len(text) - 5)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def make(category: str) -> dict[str, str]:
    body = random.choice(TEMPLATES[category]).format(
        oid=order_id(), n=random.randint(2, 9), day=random.choice(DAYS)
    )
    urgent = category == "complaint" and random.random() < 0.5
    if random.random() < 0.18:
        body = random.choice(URGENT_PHRASES) + " " + body
        urgent = True
    parts = [random.choice(GREETINGS), typo(body), random.choice(SIGN_OFFS), random.choice(NAMES)]
    text = "\n".join(p for p in parts if p)
    if random.random() < 0.3:
        text = text.lower()
    return {"text": text, "category": category, "urgency": "high" if urgent else "normal"}


def main() -> None:
    rows = [make(c) for c in TEMPLATES for _ in range(120)]
    random.shuffle(rows)
    out = Path(__file__).parent / "train_emails.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "category", "urgency"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
