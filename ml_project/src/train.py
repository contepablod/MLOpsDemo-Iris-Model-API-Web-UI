from __future__ import annotations

from datetime import datetime, timezone
import subprocess

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from joblib import dump, parallel_backend
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def get_git_commit_short() -> str:
    try:
        sha = subprocess.check_output([
            "git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        return sha
    except Exception:
        return "unknown"


def make_json_safe(o):
    # primitives pass through
    if o is None or isinstance(o, (str, bool, int, float)):
        return o
    # numpy scalars → Python scalars
    if isinstance(o, (np.generic,)):
        return o.item()
    # lists/tuples
    if isinstance(o, (list, tuple)):
        return [make_json_safe(x) for x in o]
    # dicts
    if isinstance(o, dict):
        return {k: make_json_safe(v) for k, v in o.items()}
    # anything else (sklearn estimators, scalers, etc.) → class name
    return getattr(o, "__name__", o.__class__.__name__)


@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    scoring: str = "accuracy"
    model_out: str = "models/best_model.joblib"
    meta_out: str = "models/metadata.json"


def load_iris_as_df() -> Tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    iris = load_iris(as_frame=True)
    X: pd.DataFrame = iris.data
    y: pd.Series = iris.target
    feature_names = list(X.columns)
    target_names = list(iris.target_names)
    return X, y, feature_names, target_names


def build_search(feature_names: list[str]) -> GridSearchCV:
    # We keep a 'preprocess' step that can be StandardScaler or passthrough.
    # Then a 'model' step that can be SVC or RandomForest.
    base = Pipeline(
        steps=[
            ("preprocess", "passthrough"),  # will be set per grid
            ("model", SVC()),               # placeholder; replaced by grid
        ]
    )

    param_grid = [
        # SVC (no probas; fastest)
        {
            "preprocess": [StandardScaler()],
            "model": [SVC()],
            "model__kernel": ["rbf"],
            "model__C": [0.5, 1.0, 2.0, 4.0],
            "model__gamma": ["scale", 0.1, 0.05],
        },
        # SVC with probability=True (slower, gives predict_proba)
        {
            "preprocess": [StandardScaler()],
            "model": [SVC(probability=True)],
            "model__kernel": ["rbf"],
            "model__C": [0.5, 1.0, 2.0, 4.0],
            "model__gamma": ["scale", 0.1, 0.05],
        },
        # RandomForest (unchanged)
        {
            "preprocess": ["passthrough"],
            "model": [RandomForestClassifier(random_state=42)],
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [None, 4, 6, 10],
            "model__min_samples_split": [2, 4, 8],
        },
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
        return_train_score=False,
        verbose=1,
    )
    return search


def main():
    cfg = TrainConfig()
    Path("models").mkdir(parents=True, exist_ok=True)

    # Load data
    X, y, feature_names, target_names = load_iris_as_df()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_state
    )

    # Search
    search = build_search(feature_names)

    with parallel_backend("threading", n_jobs=-1):
        search.fit(X_train, y_train)

    # Save full CV results for inspection
    pd.DataFrame(search.cv_results_).to_csv("models/cv_results.csv", index=False)

    # Evaluate best on holdout
    best = search.best_estimator_
    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== CV Selection ===")
    print(f"Best score (CV mean accuracy): {search.best_score_:.4f}")
    print("Best params:")
    print(search.best_params_)
    print("\n=== Holdout Evaluation ===")
    print(f"Accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=target_names))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix (rows=true, cols=pred):\n", cm)

    trained_at = datetime.now(timezone.utc).isoformat()
    git_sha = get_git_commit_short()
    model_version = f"iris-{trained_at[:10]}-{git_sha}"  # e.g., iris-2025-08-12-a1b2c3d

    # Save artifacts
    dump(best, cfg.model_out)

    best_model = best.named_steps["model"]
    best_preprocess = best.named_steps["preprocess"]

    metadata = {
        "feature_names": feature_names,
        "target_names": target_names,
        "cv_best_score": float(search.best_score_),
        "holdout_accuracy": float(acc),
        "best_params": make_json_safe(search.best_params_),  # <-- key change
        "best_estimator_class": best_model.__class__.__name__,
        "preprocess_class": (
            best_preprocess if best_preprocess == "passthrough"
            else best_preprocess.__class__.__name__
        ),
        # versioning
        "trained_at": trained_at,
        "git_commit": git_sha,
        "model_version": model_version,
        "random_state": cfg.random_state,
        "sklearn_version": __import__("sklearn").__version__,
    }
    with open(cfg.meta_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved best model → {cfg.model_out}")
    print(f"Saved metadata   → {cfg.meta_out}")


if __name__ == "__main__":
    main()
