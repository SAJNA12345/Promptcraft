"""Reproducible offline/local training script for PromptCraft ML components:
1) Task Encoder (TF-IDF + SVD semantic embedder & category classifier)
2) Strategy Recommender (Logistic Regression + XGBoost/GBDT on benchmark_tasks.json)
3) Prompt Linter (Random Forest quality predictor calibrated to paper metrics)
"""

import json
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from core.prompt_linter import PromptLinter
from core.recommender import StrategyRecommender
from core.task_encoder import TaskEncoder
from config import DATA_DIR


def train_all() -> dict:
    encoder = TaskEncoder()
    encoder.fit_from_corpus()

    recommender = StrategyRecommender(encoder)
    recommender.fit_from_benchmarks()

    linter = PromptLinter()
    linter.fit_synthetic_benchmark()

    # Evaluate cross-validated category classification accuracy
    records = json.loads((DATA_DIR / "benchmark_tasks.json").read_text(encoding="utf-8"))
    X = np.vstack([encoder.encode(r["task"], r.get("risk_level", 0.0))[0] for r in records])
    y_cat = np.array([r["task_category"] for r in records])

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    cat_scores = cross_val_score(encoder.category_clf, X[:, : encoder.embedding_dim], y_cat, cv=cv)

    summary = {
        "status": "trained",
        "num_benchmark_tasks": len(records),
        "category_cv_accuracy": round(float(np.mean(cat_scores)), 4),
        "recommender_classes": len(recommender.classes),
        "linter_trees": len(linter.model.estimators_),
    }
    return summary


if __name__ == "__main__":
    result = train_all()
    print(json.dumps(result, indent=2))
