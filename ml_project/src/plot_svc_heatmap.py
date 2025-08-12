from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

CSV = Path("models/cv_results.csv")
OUT = Path("models/svc_heatmap.png")


def main():
    df = pd.read_csv(CSV)

    # detect columns robustly for both plain SVC and calibrated SVC
    # plain: param_model__C, param_model__gamma
    # calibrated: param_model__estimator__C, param_model__estimator__gamma
    c_col = None
    g_col = None
    for c in df.columns:
        if c.endswith("__C") and c.startswith("param_model"):
            c_col = c
        if c.endswith("__gamma") and c.startswith("param_model"):
            g_col = c
    if c_col is None or g_col is None or "mean_test_score" not in df.columns:
        print("Could not find SVC hyperparam columns in cv_results.csv")
        return

    # keep only rows where these hyperparams are not NaN (i.e., SVC variants)
    svc_df = df.dropna(subset=[c_col, g_col]).copy()
    if svc_df.empty:
        print("No SVC rows found in cv_results.csv")
        return

    # coerce to numeric (gamma may be 'scale' -> NaN; keep only numeric gamma)
    svc_df = svc_df[pd.to_numeric(svc_df[g_col], errors="coerce").notna()]
    svc_df[c_col] = pd.to_numeric(svc_df[c_col])
    svc_df[g_col] = pd.to_numeric(svc_df[g_col])

    pivot = svc_df.pivot_table(
        index=c_col, columns=g_col, values="mean_test_score", aggfunc="max"
    ).sort_index(ascending=True)

    plt.figure(figsize=(6, 5))
    plt.imshow(pivot.values, aspect="auto", origin="lower")
    plt.xticks(range(pivot.shape[1]), [f"{v:g}" for v in pivot.columns], rotation=45)
    plt.yticks(range(pivot.shape[0]), [f"{v:g}" for v in pivot.index])
    plt.xlabel("gamma")
    plt.ylabel("C")
    plt.title("SVC CV Accuracy (C × gamma)")
    plt.colorbar(label="mean_test_score")
    plt.tight_layout()
    plt.savefig(OUT, dpi=150)
    print(f"Saved heatmap → {OUT}")

if __name__ == "__main__":
    main()
