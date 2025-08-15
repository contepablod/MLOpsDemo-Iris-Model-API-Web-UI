from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import dump, parallel_backend
from mlflow.models import infer_signature
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

from ml_project.src.quality import compute_reference_stats, validate_df_basic, validate_with_gx


@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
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


def build_search(
    feature_names: list[str],
    *,
    include_svc_proba: bool = True,
    include_calibrated_svc: bool = True,
    include_rf: bool = True,
    calibration_method: str = "sigmoid",
    scoring_mode: str = "both",  # "both" | "accuracy" | "nll"
    refit_metric: str = "nll",  # "nll" | "accuracy")
) -> GridSearchCV:

    base = Pipeline(steps=[("preprocess", "passthrough"), ("model", SVC())])

    param_grid = []

    if include_svc_proba:
        param_grid.append(
            {
                "preprocess": [StandardScaler()],
                "model": [SVC(probability=True)],
                "model__kernel": ["rbf"],
                "model__C": [0.5, 1.0, 2.0, 4.0],
                "model__gamma": ["scale", 0.1, 0.05],
            }
        )

    if include_calibrated_svc:
        param_grid.append(
            {
                "preprocess": [StandardScaler()],
                "model": [
                    CalibratedClassifierCV(SVC(kernel="rbf"), method=calibration_method, cv=5)
                ],
                "model__estimator__C": [0.5, 1.0, 2.0, 4.0],
                "model__estimator__gamma": ["scale", 0.1, 0.05],
            }
        )

    if include_rf:
        param_grid.append(
            {
                "preprocess": ["passthrough"],
                "model": [RandomForestClassifier(random_state=42)],
                "model__n_estimators": [100, 200, 400],
                "model__max_depth": [None, 4, 6, 10],
                "model__min_samples_split": [2, 4, 8],
            }
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Multi-metric scoring; refit by log-loss (probability quality)
    scoring = {"acc": "accuracy", "nll": "neg_log_loss"}
    if scoring_mode == "both":
        scoring = {"acc": "accuracy", "nll": "neg_log_loss"}
        refit = "nll" if refit_metric == "nll" else "acc"
    elif scoring_mode == "accuracy":
        scoring, refit = "accuracy", True
    elif scoring_mode == "nll":
        scoring, refit = "neg_log_loss", True
    else:
        raise ValueError(f"Unknown scoring_mode: {scoring_mode}")

    search = GridSearchCV(
        estimator=base,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=None,  # threading backend used at fit-time
        refit=refit,
        return_train_score=False,
        verbose=1,
    )
    return search


# ---- Calibration utilities ----


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    """
    Proper multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2
    where y_k is one-hot.
    """
    Y = label_binarize(y_true, classes=np.arange(n_classes))
    # label_binarize can return fewer columns if some classes are absent;
    # pad if needed
    if Y.shape[1] != n_classes:
        Z = np.zeros((Y.shape[0], n_classes), dtype=float)
        Z[:, : Y.shape[1]] = Y
        Y = Z
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def reliability_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(conf, bins) - 1
    bin_acc, bin_conf, bin_count = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            bin_conf.append(conf[mask].mean())
            bin_acc.append(correct[mask].mean())
            bin_count.append(mask.sum())
        else:
            bin_conf.append((bins[b] + bins[b + 1]) / 2)
            bin_acc.append(np.nan)
            bin_count.append(0)
    return np.array(bin_conf), np.array(bin_acc), np.array(bin_count)


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE (confidence binning): sum over bins of
    |acc(bin) - conf(bin)| * (bin_size / N).
    Uses max-class confidence for each sample.
    """
    conf = proba.max(axis=1)
    preds = proba.argmax(axis=1)
    correct = (preds == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y_true)
    for i in range(n_bins):
        left, right = bins[i], bins[i + 1]
        # include right edge in the last bin
        in_bin = (conf > left) & (conf <= right if i < n_bins - 1 else conf <= right)
        if not np.any(in_bin):
            continue
        bin_acc = correct[in_bin].mean()
        bin_conf = conf[in_bin].mean()
        ece += abs(bin_acc - bin_conf) * (in_bin.sum() / N)
    return float(ece)


# ---- Plot helpers ----


def plot_learning_curve_fig(estimator, X, y, out_path: Path):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # start at 30% to avoid mono-class slices
    train_sizes = np.linspace(0.3, 1.0, 5)
    sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, train_sizes=train_sizes, shuffle=True, random_state=42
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


def plot_confusion_matrix_png(cm: np.ndarray, labels: list[str], out_path: Path):
    plt.figure(figsize=(4.5, 4))
    im = plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(labels)), labels, rotation=30, ha="right")
    plt.yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.colorbar(im, shrink=0.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_reliability_diagram(
    conf: np.ndarray, correct: np.ndarray, out_path: Path, n_bins: int = 10
):
    bconf, bacc, bcount = reliability_bins(conf, correct, n_bins)
    plt.figure(figsize=(5.5, 5))
    # Plot perfect calibration
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect")
    # Plot empirical
    mask = ~np.isnan(bacc)
    plt.plot(bconf[mask], bacc[mask], marker="o", label="Empirical")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram (max prob)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train_run(
    *,
    test_size: float | None = None,
    random_state: int | None = None,
    include_svc_proba: bool = True,
    include_calibrated_svc: bool = True,
    include_rf: bool = True,
    calibration_method: str = "sigmoid",
    scoring_mode: str = "both",
    refit_metric: str = "nll",
) -> None:
    cfg = TrainConfig()
    if test_size is not None:
        cfg.test_size = test_size
    if random_state is not None:
        cfg.random_state = random_state

    models_dir = Path(cfg.plots_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("file:mlruns")
    mlflow.set_experiment("iris-classifier")

    X, y, feature_names, target_names = load_iris_as_df()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )

    # Validation
    # Validate training features (basic)
    val = validate_df_basic(X_train)
    if not val.passed:
        print("Data validation issues:", val.issues)

    # Optionally enforce hard fail:
    # if not val.passed:
    #     raise ValueError(f"Data validation failed: {val.issues}")

    # Optional GX suite if present
    suite_path = Path("data_quality/ge_expectations/iris_basic.json")
    gx_val = validate_with_gx(X_train, suite_path)  # returns None if GE/suite missing

    # Compute & save reference stats for drift
    ref_stats = compute_reference_stats(X_train)
    Path("models/ref_stats.json").write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    search = build_search(
        feature_names,
        include_svc_proba=include_svc_proba,
        include_calibrated_svc=include_calibrated_svc,
        include_rf=include_rf,
        calibration_method=calibration_method,
        scoring_mode=scoring_mode,
        refit_metric=refit_metric,
    )

    with parallel_backend("threading", n_jobs=-1):
        search.fit(X_train, y_train)
    # Evaluate best
    best = search.best_estimator_
    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Probabilities & calibration metrics
    proba = best.predict_proba(X_test)  # all models in the grid support this
    n_classes = len(target_names)  # 3 for Iris
    nll = log_loss(y_test, proba)
    brier = multiclass_brier_score(
        y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test,
        proba,
        n_classes,
    )

    # Reliability (for plotting)
    conf = proba.max(axis=1)
    correct = (y_pred == (y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test)).astype(
        float
    )

    # ECE expects proba + true labels in your implementation
    ece = expected_calibration_error(
        proba,
        y_test.to_numpy() if hasattr(y_test, "to_numpy") else y_test,
        n_bins=10,
    )

    # Provenance of probabilities
    model_step = best.named_steps["model"]
    is_calibrated = isinstance(model_step, CalibratedClassifierCV)
    if is_calibrated:
        calibration_method = getattr(model_step, "method", "sigmoid")
    elif hasattr(model_step, "probability") and getattr(model_step, "probability", False):
        calibration_method = "svc_probability"
    else:
        calibration_method = "native"  # e.g., RandomForest

    print("=== CV Selection ===")
    print(f"Best params: {search.best_params_}")
    print("(Refit metric: neg_log_loss)")
    print("=== Holdout Evaluation ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Log-loss: {nll:.4f}")
    print(f"Brier (multi-class): {brier:.4f}")
    print(f"ECE (10 bins): {ece:.4f}")
    print(
        "Classification report:", classification_report(y_test, y_pred, target_names=target_names)
    )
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
        "cv": {
            "best_score": float(search.best_score_),
            "refit_metric": search.refit if hasattr(search, "refit") else "accuracy",
            "best_params": make_json_safe(search.best_params_),
        },
        "holdout": {
            "accuracy": float(acc),
            "log_loss": float(nll),
            "brier_score": float(brier),
            "ece_10bin": float(ece),
            "confusion_matrix": cm.tolist(),
            "n_test": int(len(y_test)),
        },
        "probability": {
            "has_predict_proba": True,
            "calibrated": bool(is_calibrated),
            # "sigmoid"/"isotonic"/"svc_probability"/"native"
            "calibration_method": calibration_method,
            "model_step_class": model_step.__class__.__name__,
        },
        "sklearn_version": __import__("sklearn").__version__,
        "random_state": cfg.random_state,
    }
    Path(cfg.meta_out).write_text(json.dumps(make_json_safe(metadata), indent=2), encoding="utf-8")

    # metadata extension
    metadata["validation"] = {
        "basic_passed": bool(val.passed),
        "issues": val.issues[:10],  # cap size
        "gx_passed": (gx_val.passed if gx_val is not None else None),
        "gx_issues": (gx_val.issues[:10] if gx_val is not None else None),
    }
    metadata["drift_reference"] = {
        "stats_path": "models/ref_stats.json",
        "n_bins": ref_stats["n_bins"],
    }

    # Permutation importance on holdout
    perm = permutation_importance(
        best, X_test, y_test, n_repeats=25, random_state=cfg.random_state, n_jobs=-1
    )
    pi_mean = perm.importances_mean
    pi_std = perm.importances_std

    # Save permutation importance bar (descending)
    order = np.argsort(-pi_mean)
    plt.figure(figsize=(6, 4))
    plt.bar(np.array(feature_names)[order], pi_mean[order], yerr=pi_std[order])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Permutation importance (mean Δscore)")
    plt.title("Global feature importance (Permutation)")
    plt.tight_layout()
    plt.savefig(Path(cfg.plots_dir) / "perm_importance.png", dpi=150)
    plt.close()

    # RF Gini importance if available
    rf_importance = None
    model_step = best.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        rf_importance = {
            feature_names[i]: float(model_step.feature_importances_[i])
            for i in range(len(feature_names))
        }
        plt.figure(figsize=(6, 4))
        rf_order = np.argsort(-model_step.feature_importances_)
        plt.bar(np.array(feature_names)[rf_order], model_step.feature_importances_[rf_order])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Gini importance")
        plt.title("RandomForest Gini importance")
        plt.tight_layout()
        plt.savefig(Path(cfg.plots_dir) / "rf_gini_importance.png", dpi=150)
        plt.close()

    # Pick top-2 features (prefer RF importances if available, else permutation)
    if rf_importance is not None:
        top2 = [k for k, _ in sorted(rf_importance.items(), key=lambda kv: -kv[1])[:2]]
    else:
        top2 = list(np.array(feature_names)[order[:2]])

    # PDP + ICE for top features (kind="both" overlays ICE on PDP)
    for feat in top2:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        # Decide target only when needed (multiclass)
        clf = getattr(best, "named_steps", {}).get("model", best)
        classes_ = getattr(clf, "classes_", None)
        is_multiclass = classes_ is not None and len(classes_) > 2

        features_to_plot = feature_names  # or a subset
        if is_multiclass:
            for cls_idx, cls_name in enumerate(classes_):
                fig, axes = plt.subplots(
                    1, len(features_to_plot), figsize=(4 * len(features_to_plot), 3)
                )
                if len(features_to_plot) == 1:
                    axes = [axes]
                for ax, feat in zip(axes, features_to_plot):
                    PartialDependenceDisplay.from_estimator(
                        best, X, [feat], target=cls_idx, kind="both", ax=ax
                    )
                    ax.set_title(f"{feat} → P(class={cls_idx})")
                fig.tight_layout()
                fig.savefig(models_dir / f"pdp_class_{cls_idx}.png", dpi=150)
                plt.close(fig)
        else:
            fig, axes = plt.subplots(
                1, len(features_to_plot), figsize=(4 * len(features_to_plot), 3)
            )
            if len(features_to_plot) == 1:
                axes = [axes]
            for ax, feat in zip(axes, features_to_plot):
                PartialDependenceDisplay.from_estimator(best, X, [feat], kind="both", ax=ax)
            fig.tight_layout()
            fig.savefig(models_dir / "pdp.png", dpi=150)
            plt.close(fig)

    # --- Add to metadata ---
    metadata.setdefault("explain", {})
    metadata["explain"]["permutation_importance"] = {
        "mean": {feature_names[i]: float(pi_mean[i]) for i in range(len(feature_names))},
        "std": {feature_names[i]: float(pi_std[i]) for i in range(len(feature_names))},
    }
    metadata["explain"]["rf_gini_importance"] = rf_importance
    metadata["explain"]["pdp_top_features"] = top2

    # re-write metadata with explain info
    Path(cfg.meta_out).write_text(json.dumps(make_json_safe(metadata), indent=2), encoding="utf-8")

    # MLflow
    with mlflow.start_run(run_name=f"{model_class}-{trained_at[:19]}"):
        # ... your existing params & metrics
        mlflow.log_artifact("models/ref_stats.json")
        # Also log validation report
        Path("models/validation.json").write_text(
            json.dumps(
                {
                    "basic": val.__dict__,
                    "gx": (gx_val.__dict__ if gx_val is not None else None),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        mlflow.log_artifact("models/validation.json")

    # Persist CV results
    pd.DataFrame(search.cv_results_).to_csv(cfg.cv_csv, index=False)

    # Plots
    plot_learning_curve_fig(best, X, y, models_dir / "learning_curve.png")
    plot_confidence_hist(best, X_test, models_dir / "confidence_hist.png")
    plot_confusion_matrix_png(cm, target_names, models_dir / "confusion_matrix.png")
    plot_reliability_diagram(conf, correct, models_dir / "calibration_curve.png")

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
                "holdout_accuracy": float(acc),
                "holdout_log_loss": float(nll),
                "holdout_brier": float(brier),
                "holdout_ece_10": float(ece),
            }
        )
        # Artifacts
        for p in [
            cfg.cv_csv,
            cfg.meta_out,
            cfg.model_out,
            str(models_dir / "learning_curve.png"),
            str(models_dir / "confidence_hist.png"),
            str(models_dir / "confusion_matrix.png"),
            str(models_dir / "calibration_curve.png"),
        ]:
            if Path(p).exists():
                mlflow.log_artifact(p)
        # Log model (optional signature could be added later)
        input_example = X_train.head(2)
        signature = infer_signature(X_train, best.predict(X_train))

        mlflow.sklearn.log_model(
            best,
            name="model",  # keep as-is; the warning is informational
            signature=signature,
            input_example=input_example,
        )

    # MLflow: log artifacts
    with contextlib.suppress(Exception):
        mlflow.log_artifact(str(Path(cfg.plots_dir) / "perm_importance.png"))
        if rf_importance is not None:
            mlflow.log_artifact(str(Path(cfg.plots_dir) / "rf_gini_importance.png"))
        for feat in top2:
            p = Path(cfg.plots_dir) / f"pdp_ice_{feat.replace(' ', '_')}.png"
            if p.exists():
                mlflow.log_artifact(str(p))

    print(f"Saved best model → {cfg.model_out}")
    print(f"Saved metadata   → {cfg.meta_out}")
    print(f"Saved CV results → {cfg.cv_csv}")
    print(
        "Saved plots      → confusion_matrix.png,\
        calibration_curve.png,\
        learning_curve.png,\
        confidence_hist.png"
    )


def main():
    train_run()


if __name__ == "__main__":
    main()
