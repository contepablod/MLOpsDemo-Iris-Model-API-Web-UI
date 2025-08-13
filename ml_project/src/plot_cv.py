from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CSV_PATH = Path("models/cv_results.csv")
OUT_PATH = Path("models/cv_comparison.png")


def model_family(param_model_str: str) -> str:
    s = str(param_model_str)
    if "RandomForestClassifier" in s:
        return "RandomForest"
    if "CalibratedClassifierCV" in s:
        return "Calibrated SVC"
    if "SVC" in s:
        return "SVC"
    return "Other"


def pick_score_col(df: pd.DataFrame) -> str:
    preferred = ["mean_test_score", "mean_test_acc", "mean_test_accuracy", "mean_test_nll"]
    for c in preferred:
        if c in df.columns:
            return c
    candidates = [c for c in df.columns if c.startswith("mean_test_")]
    if not candidates:
        raise KeyError("No mean_test_* columns found in cv_results.csv")
    return candidates[0]


def main():
    df = pd.read_csv(CSV_PATH)
    if "param_model" not in df.columns:
        raise KeyError("param_model column not found in cv_results.csv")

    score_col = pick_score_col(df)
    df["model_family"] = df["param_model"].astype(str).apply(model_family)

    best_per_family = (
        df.groupby("model_family")[score_col]
        .max()
        .reset_index()
        .sort_values(score_col, ascending=False)
    )

    plt.figure(figsize=(6, 4))
    plt.bar(best_per_family["model_family"], best_per_family[score_col])
    plt.title("CV Best Score by Model Family")
    plt.ylabel(score_col.replace("mean_test_", "").replace("_", " "))
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    print(f"Saved plot → {OUT_PATH}")


if __name__ == "__main__":
    main()
