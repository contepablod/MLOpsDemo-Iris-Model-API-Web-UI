from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from joblib import load


def load_model(model_path: str):
    model = load(model_path)
    return model


def ensure_columns(df: pd.DataFrame, expected_cols: List[str]) -> pd.DataFrame:
    # If the user supplied exactly 4 columns but unnamed, assume order = expected_cols
    if set(df.columns) == set(expected_cols):
        return df[expected_cols]
    if len(df.columns) == len(expected_cols) and not set(df.columns).issubset(set(expected_cols)):
        # unnamed or mismatch: rename to expected order
        df = df.copy()
        df.columns = expected_cols
        return df
    # If missing columns, raise a helpful error
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise ValueError(
            f"Input CSV missing columns: {sorted(missing)}. "
            f"Expected columns exactly: {expected_cols}"
        )
    return df[expected_cols]


def main():
    parser = argparse.ArgumentParser(
        description="Predict Iris classes from a CSV using a saved model."
    )
    parser.add_argument(
        "--model-path", default="models/best_model.joblib",
        help="Path to the saved joblib model."
    )
    parser.add_argument(
        "--meta-path", default="models/metadata.json",
        help="Path to training metadata JSON (for feature order and labels)."
    )
    parser.add_argument(
        "--input-csv", required=True,
        help="Path to input CSV with feature columns."
    )
    parser.add_argument(
        "--output-csv", default="predictions.csv",
        help="Where to write predictions CSV."
    )
    args = parser.parse_args()

    model = load_model(args.model_path)

    # Load metadata for column order and labels
    meta = json.loads(Path(args.meta_path).read_text(encoding="utf-8"))
    expected_cols: List[str] = meta["feature_names"]
    target_names: List[str] = meta["target_names"]

    df = pd.read_csv(args.input_csv)
    X = ensure_columns(df, expected_cols)

    preds = model.predict(X)
    proba = None
    # not all classifiers have predict_proba (e.g., SVC without probability=True)
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
        except Exception:
            proba = None

    out = df.copy()
    out["prediction_id"] = preds
    out["prediction_label"] = [target_names[i] for i in preds]

    # Optionally include probability of the predicted class if available
    if proba is not None:
        best_p = proba[np.arange(len(preds)), preds]
        out["prediction_confidence"] = best_p

    out.to_csv(args.output_csv, index=False)
    print(f"Wrote predictions → {args.output_csv}")


if __name__ == "__main__":
    main()
