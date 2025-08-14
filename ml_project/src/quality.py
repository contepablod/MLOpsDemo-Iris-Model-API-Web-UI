# ml_project/src/quality.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]


@dataclass
class ValidationResult:
    passed: bool
    issues: list[str]
    summary: dict[str, dict]


# ---------- Lightweight validation (no GE required) ----------
def validate_df_basic(df: pd.DataFrame, features: list[str] = FEATURES) -> ValidationResult:
    issues: list[str] = []
    summary: dict[str, dict] = {}
    # columns
    missing = [c for c in features if c not in df.columns]
    if missing:
        issues.append(f"Missing columns: {missing}")
    # non-null + finite + reasonable ranges
    for c in features:
        if c not in df.columns:
            continue
        s = df[c]
        nn = int(s.notna().sum())
        inf = int(np.isfinite(s.astype(float)).sum())
        summary[c] = {
            "non_null": nn,
            "finite": inf,
            "min": float(np.nanmin(s)),
            "max": float(np.nanmax(s)),
            "mean": float(np.nanmean(s)),
            "std": float(np.nanstd(s)),
        }
        if nn != len(df):
            issues.append(f"Nulls in {c}: {len(df)-nn}")
        if inf != len(df):
            issues.append(f"Non-finite in {c}: {len(df)-inf}")
        # loose sanity ranges for iris
        if not (0.0 <= summary[c]["min"] <= 10.0 and 0.0 <= summary[c]["max"] <= 10.0):
            issues.append(
                f"Out-of-range values in {c} (min={summary[c]['min']}, max={summary[c]['max']})"
            )
    return ValidationResult(passed=len(issues) == 0, issues=issues, summary=summary)


# ---------- Reference stats (for drift) ----------
def compute_reference_stats(
    df: pd.DataFrame, features: list[str] = FEATURES, n_bins: int = 10
) -> dict:
    stats = {"n_bins": n_bins, "features": features, "bins": {}, "moments": {}}
    for c in features:
        x = df[c].to_numpy(dtype=float)
        # quantile-based bins are more stable
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(x, qs))
        if len(edges) < 2:
            edges = np.array([x.min(), x.max() + 1e-6])
        hist, _ = np.histogram(x, bins=edges)
        p = hist / max(1, hist.sum())
        stats["bins"][c] = edges.tolist()
        stats["moments"][c] = {"mean": float(x.mean()), "std": float(x.std())}
        stats["moments"][c]["p"] = p.tolist()
    return stats


def _hist_proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(x, bins=edges)
    p = hist / max(1, hist.sum())
    # avoid zeros
    p = np.clip(p, 1e-12, 1.0)
    # renormalize if clipped
    p = p / p.sum()
    return p


def psi_kl_for_feature(
    ref_edges: np.ndarray, ref_p: np.ndarray, cur_x: np.ndarray
) -> tuple[float, float]:
    q = _hist_proportions(cur_x, ref_edges)
    # PSI: sum (q - p)*ln(q/p)
    psi = float(np.sum((q - ref_p) * np.log(q / ref_p)))
    # KL(ref || cur): sum p * ln(p/q)
    kl = float(np.sum(ref_p * np.log(ref_p / q)))
    return psi, kl


def drift_report(current_df: pd.DataFrame, ref_stats: dict) -> dict:
    features = ref_stats["features"]
    report = {"per_feature": {}, "overall": {"mean_psi": None, "max_psi": None}}
    psis = []
    for c in features:
        edges = np.array(ref_stats["bins"][c], dtype=float)
        ref_p = np.array(ref_stats["moments"][c]["p"], dtype=float)
        cur_x = current_df[c].to_numpy(dtype=float)
        psi, kl = psi_kl_for_feature(edges, ref_p, cur_x)
        sev = (
            "OK"
            if psi < 0.1
            else ("SLIGHT" if psi < 0.2 else ("MODERATE" if psi < 0.3 else "SEVERE"))
        )
        report["per_feature"][c] = {"psi": psi, "kl_ref_cur": kl, "severity": sev}
        psis.append(psi)
    if psis:
        report["overall"]["mean_psi"] = float(np.mean(psis))
        report["overall"]["max_psi"] = float(np.max(psis))
    return report


# ---------- Optional Great Expectations ----------
def validate_with_gx(df: pd.DataFrame, suite_path: Path) -> ValidationResult | None:
    import importlib

    if importlib.util.find_spec("great_expectations") is None:
        return None
    try:
        suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    # Minimal runner: check basic expectations we stored
    issues = []
    for exp in suite.get("expectations", []):
        if exp.get("expectation_type") == "expect_columns_to_exist":
            for col in exp["kwargs"]["column_list"]:
                if col not in df.columns:
                    issues.append(f"Missing column (GX): {col}")
        if exp.get("expectation_type") == "expect_column_values_to_not_be_null":
            col = exp["kwargs"]["column"]
            if df[col].isna().any():
                issues.append(f"Nulls in {col} (GX)")
    passed = len(issues) == 0
    return ValidationResult(passed=passed, issues=issues, summary={})
