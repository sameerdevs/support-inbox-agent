"""Train the classical NLP models: email category and urgency.

Pipeline: TF-IDF (word 1-2 grams + character 3-5 grams, robust to typos) -> logistic
regression. Trained on the synthetic set, evaluated on the hand-written test set.
Writes models/classifier.joblib and models/metrics.json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "train_emails.csv"
TEST = ROOT / "data" / "test_emails.csv"
OUT = ROOT / "models"


def load(path: Path) -> tuple[list[str], list[str], list[str]]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows], [r["urgency"] for r in rows]


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    return Pipeline([("features", features), ("clf", model)])


def main() -> dict:
    x_train, cat_train, urg_train = load(TRAIN)
    x_test, cat_test, urg_test = load(TEST)

    category_model = build_pipeline().fit(x_train, cat_train)
    urgency_model = build_pipeline().fit(x_train, urg_train)

    cat_pred = category_model.predict(x_test)
    urg_pred = urgency_model.predict(x_test)
    metrics = {
        "train_size": len(x_train),
        "test_size": len(x_test),
        "category_accuracy": round(accuracy_score(cat_test, cat_pred), 3),
        "urgency_accuracy": round(accuracy_score(urg_test, urg_pred), 3),
        "category_report": classification_report(
            cat_test, cat_pred, output_dict=True, zero_division=0
        ),
    }
    OUT.mkdir(exist_ok=True)
    joblib.dump({"category": category_model, "urgency": urgency_model}, OUT / "classifier.joblib")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(classification_report(cat_test, cat_pred, zero_division=0))
    print(
        f"category accuracy: {metrics['category_accuracy']}  "
        f"urgency accuracy: {metrics['urgency_accuracy']}"
    )
    return metrics


if __name__ == "__main__":
    main()
