from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CSV = Path("models/cv_results.csv")
OUT = Path("models/svc_heatmap.png")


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
    df = pd.read_csv(CSV)

    c_candidates = [c for c in df.columns if c.startswith("param_model") and c.endswith("__C")]
    g_candidates = [c for c in df.columns if c.startswith("param_model") and c.endswith("__gamma")]
    if not c_candidates or not g_candidates:
        print("Could not find SVC hyperparam columns in cv_results.csv")
        return

    def best_numeric(colnames):
        best = None
        best_count = -1
        for c in colnames:
            numeric = pd.to_numeric(df[c], errors="coerce")
            count = numeric.notna().sum()
            if count > best_count:
                best = c
                best_count = count
        return best

    c_col = best_numeric(c_candidates)
    g_col = best_numeric(g_candidates)

    svc_df = df.copy()
    svc_df[c_col] = pd.to_numeric(svc_df[c_col], errors="coerce")
    svc_df[g_col] = pd.to_numeric(svc_df[g_col], errors="coerce")
    svc_df = svc_df.dropna(subset=[c_col, g_col])
    if svc_df.empty:
        print("No SVC rows with numeric C/gamma found.")
        return

    score_col = pick_score_col(svc_df)

    pivot = svc_df.pivot_table(
        index=c_col, columns=g_col, values=score_col, aggfunc="max"
    ).sort_index(ascending=True)

    plt.figure(figsize=(6, 5))
    plt.imshow(pivot.values, aspect="auto", origin="lower")
    plt.xticks(range(pivot.shape[1]), [f"{v:g}" for v in pivot.columns], rotation=45)
    plt.yticks(range(pivot.shape[0]), [f"{v:g}" for v in pivot.index])
    plt.xlabel("gamma")
    plt.ylabel("C")
    plt.title(f"SVC CV Score (C × gamma) — {score_col}")
    plt.colorbar(label=score_col)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150)
    print(f"Saved heatmap → {OUT}")


if __name__ == "__main__":
    main()
