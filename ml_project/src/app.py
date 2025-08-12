from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")

app = FastAPI(title="Iris Classifier API", version="1.0.0")

# ---- Load artifacts at startup ----
model = None
feature_names: List[str] = []
target_names: List[str] = []

@app.on_event("startup")
def _load_artifacts():
    global model, feature_names, target_names
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model or metadata not found. Train first.")
    model = load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]
    target_names = meta["target_names"]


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
