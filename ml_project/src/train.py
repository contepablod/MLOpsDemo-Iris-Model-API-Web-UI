from __future__ import annotations

# Standard library imports
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Third-party imports
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import dump, parallel_backend
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    scoring: str = "accuracy"
    model_out: str = "models/best_model.joblib"
    meta_out: str = "models/metadata.json"
    cv_csv: str = "models/cv_results.csv"
    plots_dir: str = "models"


def make_json_safe(o):
    if o is None or isinstance(o, (str, bool, int, float)):
        return o
    if isinstance(o, (np.generic,)):
        return o.item()
    if isinstance(o, (list, tuple)):
        return [make_json_safe(x) for x in o]
    if isinstance(o, dict):
        return {k: make_json_safe(v) for k, v in o.items()}
    return getattr(o, "__name__", o.__class__.__name__)


def load_iris_as_df() -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    iris = load_iris(as_frame=True)
    X: pd.DataFrame = iris.data
    y: pd.Series = iris.target
    feature_names = list(X.columns)
    target_names = list(iris.target_names)
    return X, y, feature_names, target_names


def build_search(feature_names: list[str]) -> GridSearchCV:
    base = Pipeline(steps=[("preprocess", "passthrough"), ("model", SVC())])

    # Only include probability-capable models so the API can expose confidences
    param_grid = [
        {
            "preprocess": [StandardScaler()],
            "model": [SVC(probability=True)],
            "model__kernel": ["rbf"],
            "model__C": [0.5, 1.0, 2.0, 4.0],
            "model__gamma": ["scale", 0.1, 0.05],
        },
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
        n_jobs=None,  # we use threading backend below
        refit=True,
        return_train_score=False,
        verbose=1,
    )
    return search


def plot_learning_curve_fig(estimator, X, y, out_path: Path):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes = np.linspace(0.3, 1.0, 5)  # start at 30% to be extra safe

    # If your sklearn supports shuffle/random_state in learning_curve, do this:
    try:
        sizes, train_scores, test_scores = learning_curve(
            estimator,
            X,
            y,
            cv=cv,
            n_jobs=-1,
            train_sizes=train_sizes,
            shuffle=True,  # <- crucial
            random_state=42,
        )
    except TypeError:
        # Fallback for older sklearn: pre-shuffle X/y manually
        if isinstance(X, pd.DataFrame):
            perm = np.random.RandomState(42).permutation(len(X))
            Xs, ys = X.iloc[perm], y.iloc[perm]
        else:
            perm = np.random.RandomState(42).permutation(len(X))
            Xs, ys = X[perm], y[perm]
        sizes, train_scores, test_scores = learning_curve(
            estimator, Xs, ys, cv=cv, n_jobs=-1, train_sizes=train_sizes
        )

    plt.figure(figsize=(6, 4))
    plt.plot(sizes, train_scores.mean(axis=1), label="train")
    plt.plot(sizes, test_scores.mean(axis=1), label="cv")
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confidence_hist(estimator, X, out_path: Path):
    if not hasattr(estimator, "predict_proba"):
        return
    proba = estimator.predict_proba(X)
    max_conf = proba.max(axis=1)
    plt.figure(figsize=(6, 4))
    plt.hist(max_conf, bins=10)
    plt.xlabel("Predicted max probability")
    plt.ylabel("Count")
    plt.title("Confidence distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(estimator, X_test, y_test, feature_names, out_path: Path):
    try:
        importances = estimator.named_steps["model"].feature_importances_
        labels = feature_names
    except Exception:
        # fall back to permutation importance on whole pipeline
        r = permutation_importance(
            estimator, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1
        )
        importances = r.importances_mean
        labels = feature_names
    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(6, 4))
    plt.bar([labels[i] for i in order], [importances[i] for i in order])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Importance")
    plt.title("Feature importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    cfg = TrainConfig()
    models_dir = Path(cfg.plots_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # MLflow setup
    mlflow.set_tracking_uri("file:mlruns")
    mlflow.set_experiment("iris-classifier")

    # Load
    X, y, feature_names, target_names = load_iris_as_df()

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )

    # Search (threading backend avoids noisy process shutdown warnings)
    search = build_search(feature_names)
    with parallel_backend("threading", n_jobs=-1):
        search.fit(X_train, y_train)

    # Evaluate best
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

    # Save artifacts
    dump(best, cfg.model_out)

    trained_at = datetime.now(timezone.utc).isoformat()
    model_class = best.named_steps["model"].__class__.__name__
    preprocess = best.named_steps["preprocess"]
    preprocess_class = preprocess if preprocess == "passthrough" else preprocess.__class__.__name__

    metadata = {
        "feature_names": feature_names,
        "target_names": target_names,
        "cv_best_score": float(search.best_score_),
        "holdout_accuracy": float(acc),
        "best_params": make_json_safe(search.best_params_),
        "best_estimator_class": model_class,
        "preprocess_class": preprocess_class,
        "trained_at": trained_at,
        "random_state": cfg.random_state,
        "sklearn_version": __import__("sklearn").__version__,
    }
    Path(cfg.meta_out).write_text(json.dumps(make_json_safe(metadata), indent=2), encoding="utf-8")

    # Persist CV results
    pd.DataFrame(search.cv_results_).to_csv(cfg.cv_csv, index=False)

    # Plots
    plot_learning_curve_fig(best, X, y, models_dir / "learning_curve.png")
    plot_confidence_hist(best, X_test, models_dir / "confidence_hist.png")
    plot_feature_importance(
        best, X_test, y_test, feature_names, models_dir / "feature_importance.png"
    )

    # MLflow logging
    with mlflow.start_run(run_name=f"{model_class}-{trained_at[:19]}"):
        mlflow.log_params(
            {
                "model_class": model_class,
                "preprocess_class": preprocess_class,
                **{f"best__{k}": make_json_safe(v) for k, v in search.best_params_.items()},
            }
        )
        mlflow.log_metrics(
            {
                "cv_best_accuracy": float(search.best_score_),
                "holdout_accuracy": float(acc),
            }
        )
        # Artifacts
        mlflow.log_artifact(cfg.cv_csv)
        mlflow.log_artifact(cfg.meta_out)
        mlflow.log_artifact(cfg.model_out)
        for png in ["learning_curve.png", "confidence_hist.png", "feature_importance.png"]:
            p = models_dir / png
            if p.exists():
                mlflow.log_artifact(str(p))
        # Log model (so you can load from MLflow later)
        input_example = X_train.head(2)
        from mlflow.models import infer_signature

        signature = infer_signature(X_train, best.predict(X_train))
        mlflow.sklearn.log_model(
            best,
            name="model",  # keep as-is; the warning is informational
            signature=signature,
            input_example=input_example,
        )

    print(f"\nSaved best model → {cfg.model_out}")
    print(f"Saved metadata   → {cfg.meta_out}")
    print(f"Saved CV results → {cfg.cv_csv}")


if __name__ == "__main__":
    main()
