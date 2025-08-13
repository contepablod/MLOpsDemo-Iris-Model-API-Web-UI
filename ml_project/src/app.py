# ml_project/src/app.py
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from joblib import load
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")

# --- Globals loaded during lifespan ---
model = None
feature_names: list[str] = []
target_names: list[str] = []
metadata: dict = {}

# --- Simple in-memory request metrics ---
_metrics = {"requests": 0, "predict": 0, "predict_proba": 0, "errors": 0, "avg_ms": 0.0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load artifacts
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model or metadata not found. Train first.")
    m = load(MODEL_PATH)
    md = json.loads(META_PATH.read_text(encoding="utf-8"))

    global model, metadata, feature_names, target_names
    model = m
    metadata = md
    feature_names = metadata["feature_names"]
    target_names = metadata["target_names"]

    try:
        yield
    finally:
        # Shutdown: free refs
        model = None
        metadata = {}
        feature_names = []
        target_names = []


app = FastAPI(title="Iris Classifier API", version="1.2.0", lifespan=lifespan)

# CORS (adjust origins as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Timing/metrics middleware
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
        dur_ms = (time.perf_counter() - start) * 1000.0
        rq = max(1, _metrics["requests"])
        _metrics["avg_ms"] = (_metrics["avg_ms"] * (rq - 1) + dur_ms) / rq


# --- Schemas (Pydantic v2 style, no deprecation) ---
class IrisRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    sepal_length_cm: float = Field(..., alias="sepal length (cm)")
    sepal_width_cm: float = Field(..., alias="sepal width (cm)")
    petal_length_cm: float = Field(..., alias="petal length (cm)")
    petal_width_cm: float = Field(..., alias="petal width (cm)")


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
    # expose the useful bits; you can add more if you like
    return {
        "feature_names": feature_names,
        "target_names": target_names,
        "best_estimator_class": metadata.get("best_estimator_class"),
        "preprocess_class": metadata.get("preprocess_class"),
        "cv": metadata.get("cv"),
        "holdout": metadata.get("holdout"),
        "probability": metadata.get("probability"),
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

    results = [
        PredictResponseItem(
            prediction_id=int(p),
            prediction_label=str(target_names[int(p)]),
            prediction_confidence=(float(conf[i]) if conf is not None else None),
        )
        for i, p in enumerate(preds)
    ]
    return PredictResponse(results=results)


@app.post("/predict_proba", response_model=PredictProbaResponse)
def predict_proba(req: PredictRequest):
    _metrics["predict_proba"] += 1
    if model is None:
        raise HTTPException(500, "Model not loaded")
    if not hasattr(model, "predict_proba"):
        raise HTTPException(
            400,
            "This model does not support predict_proba."
            "Retrain with probability support or calibration.",
        )

    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    pred_ids = model.predict(X)
    prob = model.predict_proba(X)

    results = []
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
