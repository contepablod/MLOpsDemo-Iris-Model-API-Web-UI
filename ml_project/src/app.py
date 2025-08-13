from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from joblib import load
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")

app = FastAPI(title="Iris Classifier API", version="1.1.0")

# CORS for browser apps (adjust origins for your frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load artifacts ---
model = None
feature_names: list[str] = []
target_names: list[str] = []
metadata: dict = {}


@app.on_event("startup")
def _load_artifacts():
    global model, feature_names, target_names, metadata
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model or metadata not found. Train first.")
    model = load(MODEL_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    target_names = metadata["target_names"]


# --- Simple metrics ---
_metrics = {"requests": 0, "predict": 0, "predict_proba": 0, "errors": 0, "avg_ms": 0.0}


@app.middleware("http")
async def timing_mw(request: Request, call_next):
    start = time.perf_counter()
    _metrics["requests"] += 1
    try:
        resp = await call_next(request)
        return resp
    except Exception:
        _metrics["errors"] += 1
        raise
    finally:
        dur_ms = (time.perf_counter() - start) * 1000
        # running average
        _metrics["avg_ms"] = (_metrics["avg_ms"] * (_metrics["requests"] - 1) + dur_ms) / max(
            1, _metrics["requests"]
        )


# --- Schemas ---
class IrisRecord(BaseModel):
    sepal_length_cm: float = Field(..., alias="sepal length (cm)")
    sepal_width_cm: float = Field(..., alias="sepal width (cm)")
    petal_length_cm: float = Field(..., alias="petal length (cm)")
    petal_width_cm: float = Field(..., alias="petal width (cm)")

    class Config:
        populate_by_name = True


class PredictRequest(BaseModel):
    records: list[IrisRecord]


class PredictResponseItem(BaseModel):
    prediction_id: int
    prediction_label: str
    prediction_confidence: float | None


class PredictResponse(BaseModel):
    results: list[PredictResponseItem]


class PredictProbaResponseItem(BaseModel):
    prediction_id: int
    prediction_label: str
    probabilities: dict[str, float]


class PredictProbaResponse(BaseModel):
    results: list[PredictProbaResponseItem]


# --- Routes ---
@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/meta")
def meta():
    return {
        "model_version": metadata.get("model_version"),
        "trained_at": metadata.get("trained_at"),
        "best_estimator_class": metadata.get("best_estimator_class"),
        "preprocess_class": metadata.get("preprocess_class"),
        "cv_best_score": metadata.get("cv_best_score"),
        "holdout_accuracy": metadata.get("holdout_accuracy"),
        "feature_names": feature_names,
        "target_names": target_names,
    }


@app.get("/metrics")
def metrics():
    return _metrics


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    _metrics["predict"] += 1
    if model is None:
        raise HTTPException(500, "Model not loaded")

    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    preds = model.predict(X)

    conf = None
    if hasattr(model, "predict_proba"):
        try:
            prob = model.predict_proba(X)
            conf = prob[np.arange(len(preds)), preds]
        except Exception:
            conf = None

    results: list[PredictResponseItem] = []
    for i, p in enumerate(preds):
        results.append(
            PredictResponseItem(
                prediction_id=int(p),
                prediction_label=str(target_names[int(p)]),
                prediction_confidence=(float(conf[i]) if conf is not None else None),
            )
        )
    return PredictResponse(results=results)


@app.post("/predict_proba", response_model=PredictProbaResponse)
def predict_proba(req: PredictRequest):
    _metrics["predict_proba"] += 1
    if model is None:
        raise HTTPException(500, "Model not loaded")
    if not hasattr(model, "predict_proba"):
        raise HTTPException(
            400,
            "This model does not support predict_proba.\
            Retrain with probability support or calibration.",
        )

    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    pred_ids = model.predict(X)
    prob = model.predict_proba(X)

    results: list[PredictProbaResponseItem] = []
    for i, cls_id in enumerate(pred_ids):
        probs_map = {target_names[j]: float(prob[i, j]) for j in range(len(target_names))}
        results.append(
            PredictProbaResponseItem(
                prediction_id=int(cls_id),
                prediction_label=target_names[int(cls_id)],
                probabilities=probs_map,
            )
        )
    return PredictProbaResponse(results=results)
