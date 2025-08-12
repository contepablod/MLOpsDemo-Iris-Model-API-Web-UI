from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Dict

import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from joblib import load

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")


app = FastAPI(title="Iris Classifier API", version="1.0.0")

# Allow browser apps to call your API (adjust origins as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # or ["http://localhost:3000", ...]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load artifacts at startup ----
model = None
feature_names: List[str] = []
target_names: List[str] = []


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

@app.get("/meta")
def meta():
    # Expose useful bits, not everything if you prefer
    return {
        "model_version": metadata.get("model_version"),
        "trained_at": metadata.get("trained_at"),
        "git_commit": metadata.get("git_commit"),
        "best_estimator_class": metadata.get("best_estimator_class"),
        "preprocess_class": metadata.get("preprocess_class"),
        "cv_best_score": metadata.get("cv_best_score"),
        "holdout_accuracy": metadata.get("holdout_accuracy"),
        "feature_names": feature_names,
        "target_names": target_names,
    }


# ---- Schemas ----
class IrisRecord(BaseModel):
    # Use exact feature names; you can relax this if you want
    sepal_length_cm: float = Field(..., alias="sepal length (cm)")
    sepal_width_cm: float  = Field(..., alias="sepal width (cm)")
    petal_length_cm: float = Field(..., alias="petal length (cm)")
    petal_width_cm: float  = Field(..., alias="petal width (cm)")

    class Config:
        populate_by_name = True  # allow using either alias or field name in requests


class PredictRequest(BaseModel):
    records: List[IrisRecord]


class PredictResponseItem(BaseModel):
    prediction_id: int
    prediction_label: str
    prediction_confidence: Optional[float] = None


class PredictResponse(BaseModel):
    results: List[PredictResponseItem]


class PredictProbaResponseItem(BaseModel):
    prediction_id: int
    prediction_label: str
    probabilities: Dict[str, float]  # {"setosa": 0.01, "versicolor": 0.12, "virginica": 0.87}


class PredictProbaResponse(BaseModel):
    results: List[PredictProbaResponseItem]


# ---- Routes ----
@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_loaded": model is not None}



@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(500, "Model not loaded")

    # Build DataFrame in the expected order
    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    preds = model.predict(X)
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
        except Exception:
            proba = None

    results: List[PredictResponseItem] = []
    for i, p in enumerate(preds):
        confidence = None
        if proba is not None:
            confidence = float(proba[i, p])
        results.append(
            PredictResponseItem(
                prediction_id=int(p),
                prediction_label=str(target_names[p]),
                prediction_confidence=confidence,
            )
        )
    return PredictResponse(results=results)


@app.post("/predict_proba", response_model=PredictProbaResponse)
def predict_proba(req: PredictRequest):
    if model is None:
        raise HTTPException(500, "Model not loaded")
    if not hasattr(model, "predict_proba"):
        raise HTTPException(400, "This model does not support predict_proba. Retrain with probability support or calibration.")

    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    pred_ids = model.predict(X)
    prob = model.predict_proba(X)  # shape: [n_samples, n_classes]

    results: List[PredictProbaResponseItem] = []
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