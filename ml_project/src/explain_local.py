# ml_project/src/explain_local.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances


def _ensure_features(df, feature_names):
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Expected {feature_names}")
    return df[feature_names]


def _transform(best, X):
    pre = best.named_steps["preprocess"]
    return X if pre == "passthrough" else pre.transform(X)


def local_surrogate(best, X_bg, y_bg, x_row, k=30):
    """
    Build a local set around x_row that contains at least two classes,
    then fit a small OvR logistic surrogate and return class-weighted contribs.
    """
    # transforms
    pre = best.named_steps["preprocess"]

    def _tx(X):
        return X if pre == "passthrough" else pre.transform(X)

    Xb = _tx(X_bg)
    xr = _tx(x_row)

    # distances to all background points
    d = pairwise_distances(xr, Xb)[0]
    order_all = np.argsort(d)

    pred_id = int(best.predict(x_row)[0])

    # try increasing windows until we have >=2 classes
    idx = None
    for mult in (1, 2, 3, 5, 8, 16):
        k_eff = min(k * mult, len(order_all))
        cand = order_all[:k_eff]
        y_loc = y_bg.iloc[cand]
        if len(np.unique(y_loc)) >= 2 and (y_loc == pred_id).any():
            idx = cand
            break

    if idx is None:
        # still mono-class → return zeros (and keep going for counterfactual)
        return np.zeros(len(X_bg.columns)), pred_id

    # balance positives/negatives near x_row
    y_loc = y_bg.iloc[idx].to_numpy()
    pos = [i for i in idx if y_bg.iloc[i] == pred_id]
    neg = [i for i in idx if y_bg.iloc[i] != pred_id]
    half = min(len(pos), max(1, k // 2))
    half_neg = min(len(neg), max(1, k - half))
    keep = np.array(pos[:half] + neg[:half_neg])

    X_loc = X_bg.iloc[keep]
    y_loc = y_bg.iloc[keep]

    # OvR avoids the deprecation warning and works with 2+ classes
    clf = LogisticRegression(max_iter=1000)  # OvR by default in recent sklearn
    clf.fit(_tx(X_loc), y_loc)

    # contributions: coefficients for the predicted class scaled by local std
    # if classes_ is subset of global classes, map row properly
    classes = list(clf.classes_)
    if pred_id not in classes:
        # very unlikely because we forced positives; fallback zeros
        return np.zeros(len(X_bg.columns)), pred_id

    row = classes.index(pred_id)
    coefs = clf.coef_[row]  # shape (n_features,)
    stds = _tx(X_loc).std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    contrib = coefs * stds
    return contrib, pred_id


def nearest_counterfactual(best, X_bg, x_row):
    # find closest point belonging to a different predicted class
    Xb = _transform(best, X_bg)
    xr = _transform(best, x_row)
    y_pred_bg = best.predict(X_bg)
    y_pred_row = int(best.predict(x_row)[0])

    # mask opposite class
    mask = y_pred_bg != y_pred_row
    if not np.any(mask):
        return None, None, None

    dists = pairwise_distances(xr, Xb[mask])[0]
    j = np.argmin(dists)
    cf_row = X_bg[mask].iloc[[j]]
    cf_id = int(best.predict(cf_row)[0])

    deltas = (cf_row.iloc[0] - x_row.iloc[0]).to_dict()
    return cf_row.iloc[0].to_dict(), cf_id, {k: float(v) for k, v in deltas.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.joblib")
    ap.add_argument("--meta", default="models/metadata.json")
    ap.add_argument(
        "--in",
        default="ml_project/data/sample_records.csv",
        dest="csv_in",
        required=True,
        help="CSV with columns = feature_names",
    )
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--out", default="models/explain_local.json")
    ap.add_argument("--k", type=int, default=30, help="target neighborhood size")
    args = ap.parse_args()

    pipe = load(Path(args.model))
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]
    target_names = meta["target_names"]

    df = pd.read_csv(args.csv_in)
    X = _ensure_features(df, feature_names)
    x_row = X.iloc[[args.row]]

    # background = entire CSV by default (you can switch to iris or a saved train sample)
    X_bg = X
    # naive labels from the model (we don't have true y here)
    y_bg = pd.Series(pipe.predict(X_bg))

    contrib, pred_id = local_surrogate(pipe, X_bg, y_bg, x_row, k=args.k)
    pred_label = target_names[pred_id]
    proba = None
    if hasattr(pipe, "predict_proba"):
        try:
            proba = float(pipe.predict_proba(x_row)[0, pred_id])
        except Exception:
            proba = None

    cf_row, cf_id, deltas = nearest_counterfactual(pipe, X_bg, x_row)
    out = {
        "predicted_id": pred_id,
        "predicted_label": pred_label,
        "predicted_proba": proba,
        "local_surrogate_contrib": dict(zip(feature_names, [float(v) for v in contrib])),
        "counterfactual": {
            "target_id": cf_id,
            "target_label": (target_names[cf_id] if cf_id is not None else None),
            "neighbor_row": cf_row,
            "deltas": deltas,
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
