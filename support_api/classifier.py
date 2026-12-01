"""Serve the trained scikit-learn models (see classifier/train.py)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).parent.parent / "models" / "classifier.joblib")
)


@lru_cache
def _models() -> dict:
    return joblib.load(MODEL_PATH)


def classify(text: str) -> dict:
    models = _models()
    cat_probs = models["category"].predict_proba([text])[0]
    urg_probs = models["urgency"].predict_proba([text])[0]
    cat_classes = models["category"].classes_
    urg_classes = models["urgency"].classes_
    cat_idx = int(cat_probs.argmax())
    urg_idx = int(urg_probs.argmax())
    return {
        "category": str(cat_classes[cat_idx]),
        "category_confidence": round(float(cat_probs[cat_idx]), 3),
        "urgency": str(urg_classes[urg_idx]),
        "urgency_confidence": round(float(urg_probs[urg_idx]), 3),
        "all_categories": {
            str(c): round(float(p), 3) for c, p in zip(cat_classes, cat_probs, strict=True)
        },
    }
