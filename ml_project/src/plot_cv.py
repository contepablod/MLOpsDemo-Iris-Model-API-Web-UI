from __future__ import annotations
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


CSV_PATH = Path("models/cv_results.csv")
OUT_PATH = Path("models/cv_comparison.png")


def model_family(param_model_str: str) -> str:
    """
    Map the 'param-model' string to a short family label.
    Handles SVC(), RandomForestClassifier(...), CalibratedClassifierCV(...).
    """
    s = str(param_model_str)
    if "RandomForestClassifier" in s:
        return "RandomForest"
    if "CalibratedClassifierCV" in s or "SVC" in s:
        return "SVC"
    return "Other"


def main():
    df = pd.read_csv(CSV_PATH)

    # Some sklearn versions store estimators repr in 'param-model'
    # If it's missing (rare), bail with a friendly message
    if "param_model" not in df.columns:
        print("param_model column not found in cv_results.csv — is this the right file?")
        return

    df["model_family"] = df["param_model"].apply(model_family)

    # Aggregate: best mean_test_score per model family
    best_per_family = (
        df.groupby("model_family")["mean_test_score"]
          .max()
          .reset_index()
          .sort_values("mean_test_score", ascending=False)
    )

    # Plot: simple bar chart
    plt.figure(figsize=(6, 4))
    plt.bar(best_per_family["model_family"], best_per_family["mean_test_score"])
    plt.title("CV Best Score by Model Family")
    plt.ylabel("Mean CV Accuracy")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150)
    print(f"Saved plot → {OUT_PATH}")

if __name__ == "__main__":
    main()
