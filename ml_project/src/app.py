# ml_project/src/app.py
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from joblib import load
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from ml_project.src.quality import drift_report

# Prometheus Logging
# Logger (plain JSON-ish lines using stdlib)
logger = logging.getLogger("iris_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt='{"ts":"%(asctime)s","lvl":"%(levelname)s","msg":"%(message)s","module":"%(module)s"}'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Prometheus registry (explicit, avoids default global state)
REGISTRY = CollectorRegistry()
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
    registry=REGISTRY,
)
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
    registry=REGISTRY,
)
MODEL_LOADED_GAUGE = Gauge(
    "model_loaded",
    "1 if model is loaded",
    registry=REGISTRY,
)
PREDICTIONS_TOTAL = Counter(
    "predictions_total",
    "Total predictions served",
    ["endpoint"],
    registry=REGISTRY,
)

# Drift gating threshold (override in env: DRIFT_PSI_THRESHOLD=0.3)
DRIFT_PSI_THRESHOLD = float(os.environ.get("DRIFT_PSI_THRESHOLD", "0.3"))

# Keep last drift result in memory for readiness
LAST_DRIFT = None  # type: ignore

# Prometheus drift gauges
DRIFT_MEAN_PSI = Gauge(
    "drift_mean_psi",
    "Mean PSI over the recent prediction window",
    registry=REGISTRY,
)
DRIFT_MAX_PSI = Gauge(
    "drift_max_psi",
    "Max PSI over the recent prediction window",
    registry=REGISTRY,
)

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")

# --- Globals loaded during lifespan ---
model = None
feature_names: list[str] = []
target_names: list[str] = []
metadata: dict = {}
RECENT_WINDOW = deque(maxlen=500)  # recent feature rows for drift
REF_STATS = None  # loaded in lifespan

# --- Simple in-memory request metrics ---
_metrics = {"requests": 0, "predict": 0, "predict_proba": 0, "errors": 0, "avg_ms": 0.0}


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load artifacts
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model or metadata not found. Train first.")
    m = load(MODEL_PATH)
    md = json.loads(META_PATH.read_text(encoding="utf-8"))
    ref_stats_path = Path("models/ref_stats.json")
    global model, metadata, feature_names, target_names, REF_STATS
    model = m
    metadata = md
    feature_names = metadata["feature_names"]
    target_names = metadata["target_names"]
    REF_STATS = (
        json.loads(ref_stats_path.read_text(encoding="utf-8")) if ref_stats_path.exists() else None
    )
    MODEL_LOADED_GAUGE.set(1)
    logger.info("model_loaded: true")
    try:
        yield
    finally:
        MODEL_LOADED_GAUGE.set(0)
        logger.info("model_loaded: false")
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
    method = request.method
    path = request.url.path  # keep full path; Prometheus will label it

    try:
        response = await call_next(request)
        status = getattr(response, "status_code", 500)
        return response
    except Exception:
        _metrics["errors"] += 1
        status = 500
        logger.exception("request_failed")
        raise
    finally:
        dur = time.perf_counter() - start
        # rolling avg for JSON metrics
        rq = max(1, _metrics["requests"])
        _metrics["avg_ms"] = (_metrics["avg_ms"] * (rq - 1) + dur * 1000.0) / rq

        # Prometheus
        HTTP_REQUEST_DURATION.labels(method=method, path=path).observe(dur)
        HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status=str(status)).inc()

        # Structured log
        logger.info(f'request method={method} path="{path}" status={status} dur_s={dur:.6f}')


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
    RECENT_WINDOW.extend(X.to_dict(orient="records"))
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
    PREDICTIONS_TOTAL.labels(endpoint="predict").inc()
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
    PREDICTIONS_TOTAL.labels(endpoint="predict_proba").inc()
    return PredictProbaResponse(results=results)


@app.get("/livez")
def livez():
    # process is up if this runs
    return {"status": "live"}


@app.get("/readyz")
def readyz():
    ok = (model is not None) and bool(feature_names) and bool(target_names)

    # If we have a computed drift report, gate on mean PSI
    mean_psi = None
    if LAST_DRIFT and "overall" in LAST_DRIFT:
        mean_psi = LAST_DRIFT["overall"].get("mean_psi")

    if mean_psi is not None:
        ok = ok and (mean_psi < DRIFT_PSI_THRESHOLD)

    return {
        "status": "ready" if ok else "not-ready",
        "model_loaded": bool(model),
        "drift": {
            "mean_psi": mean_psi,
            "threshold": DRIFT_PSI_THRESHOLD,
            "gated": mean_psi is not None,
        },
    }


@app.get("/metrics")
def metrics_prom():
    # Prometheus scrape endpoint
    data = generate_latest(REGISTRY)
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


# (Optional) keep your old JSON metrics under a different path
@app.get("/metrics-json")
def metrics_json():
    return _metrics


@app.get("/drift")
def drift():
    if REF_STATS is None:
        raise HTTPException(404, "Reference stats not found. Train to create models/ref_stats.json")
    if len(RECENT_WINDOW) < 30:
        return {"status": "insufficient_data", "n_recent": len(RECENT_WINDOW)}

    df_recent = pd.DataFrame(list(RECENT_WINDOW))
    rep = drift_report(df_recent, REF_STATS)

    # --- NEW: store & export metrics ---
    global LAST_DRIFT
    LAST_DRIFT = rep

    mean_psi = rep["overall"].get("mean_psi")
    max_psi = rep["overall"].get("max_psi")
    if mean_psi is not None:
        DRIFT_MEAN_PSI.set(mean_psi)
    if max_psi is not None:
        DRIFT_MAX_PSI.set(max_psi)

    return rep
