from __future__ import annotations

# =============== Standard libs ===============
import asyncio
import contextlib
import inspect
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

# =============== Third-party ===============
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
from pydantic import BaseModel, ConfigDict, Field, RootModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from starlette.responses import Response

from ml_project.src.quality import drift_report

# ======================================================================
# Logging (structured/plain JSON lines using stdlib logger)
# ======================================================================
# --- Logger (plain JSON-ish lines using stdlib) ---
logger = logging.getLogger("iris_api")  # pragma: no cover
if not logger.handlers:  # pragma: no cover
    handler = logging.StreamHandler()  # pragma: no cover
    formatter = logging.Formatter(  # pragma: no cover
        fmt='{"ts":"%(asctime)s","lvl":"%(levelname)s","msg":"%(message)s","module":"%(module)s"}'
    )
    handler.setFormatter(formatter)  # pragma: no cover
    logger.addHandler(handler)  # pragma: no cover
logger.setLevel(logging.INFO)  # pragma: no cover

# ======================================================================
# Prometheus metrics (explicit registry to avoid global state collisions)
# ======================================================================
REGISTRY = CollectorRegistry()  # pragma: no cover

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
    registry=REGISTRY,
)  # pragma: no cover

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
    registry=REGISTRY,
)  # pragma: no cover

MODEL_LOADED_GAUGE = Gauge(
    "model_loaded", "1 if model is loaded", registry=REGISTRY
)  # pragma: no cover

PREDICTIONS_TOTAL = Counter(
    "predictions_total", "Total predictions served", ["endpoint"], registry=REGISTRY
)  # pragma: no cover

DRIFT_MEAN_PSI = Gauge(
    "drift_mean_psi", "Mean PSI over the recent prediction window", registry=REGISTRY
)  # pragma: no cover

DRIFT_MAX_PSI = Gauge(
    "drift_max_psi", "Max PSI over the recent prediction window", registry=REGISTRY
)  # pragma: no cover


# ======================================================================
# Config (env-driven)
# ======================================================================
MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/metadata.json")
DRIFT_PSI_THRESHOLD = float(os.environ.get("DRIFT_PSI_THRESHOLD", "0.3"))
API_BATCH_MAX = int(os.environ.get("API_BATCH_MAX", "32"))
API_BATCH_MS = float(os.environ.get("API_BATCH_MS", "5.0"))  # ms to wait for batch fill

# ======================================================================
# Globals (populated at startup)
# ======================================================================
model = None
feature_names: list[str] = []
target_names: list[str] = []
metadata: dict = {}
BATCHER: _Batcher | None = None
RECENT_WINDOW = deque(maxlen=500)  # recent rows for drift
REF_STATS = None  # loaded reference stats (train-time)
LAST_DRIFT = None  # last computed drift report (for readiness)
_metrics = {"requests": 0, "predict": 0, "predict_proba": 0, "errors": 0, "avg_ms": 0.0}


# ======================================================================
# Micro-batching helper (optional higher throughput endpoint)
# ======================================================================
class _Batcher:
    """Collect requests for a few ms and infer them as a mini-batch."""

    def __init__(self, max_batch: int, max_ms: float):
        self.max_batch = max_batch
        self.max_ms = max_ms / 1000.0
        self.q: asyncio.Queue[tuple[asyncio.Future, dict[str, object]]] = asyncio.Queue()
        self.task: asyncio.Task | None = None

    async def start(self):  # called on startup
        self.task = asyncio.create_task(self._worker())

    async def stop(self):  # called on shutdown
        if self.task:
            self.task.cancel()
            with contextlib.suppress(Exception):
                await self.task

    async def _worker(self):
        loop = asyncio.get_running_loop()
        while True:
            fut, row = await self.q.get()
            batch = [(fut, row)]
            t0 = loop.time()
            while len(batch) < self.max_batch:
                timeout = self.max_ms - (loop.time() - t0)
                if timeout <= 0:
                    break
                try:
                    fut2, row2 = await asyncio.wait_for(self.q.get(), timeout=timeout)
                    batch.append((fut2, row2))
                except asyncio.TimeoutError:
                    break

            # Build frame and predict once
            df = pd.DataFrame([r for _, r in batch])
            Xb = df[feature_names]
            preds = model.predict(Xb)
            conf = None
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(Xb)
                    conf = proba.max(axis=1)
                except Exception:
                    conf = None

            for i, (f, _) in enumerate(batch):
                label = target_names[int(preds[i])]
                f.set_result((int(preds[i]), label, (float(conf[i]) if conf is not None else None)))

    async def infer(self, row: dict[str, object]) -> tuple[int, str, float | None]:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        await self.q.put((fut, row))
        return await fut


BATCHER: _Batcher | None = None  # initialized in lifespan


# ======================================================================
# Pydantic schemas (v2 style)
# ======================================================================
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


class PredictOne(RootModel[dict[str, object]]):  # for /predict_batched
    pass


# ======================================================================
# Centralized teardown
# ======================================================================
async def _reset_state() -> None:
    """Best-effort shutdown: stop batcher and clear all module-level globals."""
    global model, feature_names, target_names, REF_STATS, LAST_DRIFT, BATCHER

    # Take a local snapshot of the current batcher, then clear the global.
    batcher = BATCHER
    BATCHER = None  # <-- make it None immediately so tests see it right away

    # Clear the rest of the module-level state.
    model = None
    feature_names = []
    target_names = []
    REF_STATS = None
    LAST_DRIFT = None
    with contextlib.suppress(Exception):
        MODEL_LOADED_GAUGE.set(0)  # pragma: no cover

    # Now stop/close the previous batcher instance (if any).
    if batcher is not None:
        closer = getattr(batcher, "stop", None) or getattr(batcher, "close", None)
        if callable(closer):
            maybe = closer()
            if inspect.iscoroutine(maybe):
                with contextlib.suppress(Exception):
                    await maybe


# ======================================================================
# Lifespan
# ======================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, metadata, feature_names, target_names, REF_STATS, BATCHER, LAST_DRIFT

    # --- Startup ---
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model or metadata not found. Train first.")
    model = load(MODEL_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    target_names = metadata["target_names"]

    ref_stats_path = Path("models/ref_stats.json")
    REF_STATS = (
        json.loads(ref_stats_path.read_text(encoding="utf-8")) if ref_stats_path.exists() else None
    )

    with contextlib.suppress(Exception):
        MODEL_LOADED_GAUGE.set(1)  # pragma: no cover
    logger.info("model_loaded: true")  # pragma: no cover

    BATCHER = _Batcher(API_BATCH_MAX, API_BATCH_MS)
    await BATCHER.start()

    try:
        yield
    finally:
        # --- Teardown ---
        await _reset_state()


# ======================================================================
# FastAPI app + CORS
# ======================================================================
app = FastAPI(title="Iris Classifier API", version="1.2.0", lifespan=lifespan)
app.add_event_handler("shutdown", _reset_state)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================================
# Middleware: timing + metrics + access log
# ======================================================================
@app.middleware("http")
async def timing_mw(request: Request, call_next):
    start = time.perf_counter()
    _metrics["requests"] += 1
    method = request.method
    path = request.url.path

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
        # rolling avg (ms) for simple JSON metrics
        rq = max(1, _metrics["requests"])
        _metrics["avg_ms"] = (_metrics["avg_ms"] * (rq - 1) + dur * 1000.0) / rq
        # Prometheus
        HTTP_REQUEST_DURATION.labels(method=method, path=path).observe(dur)
        HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status=str(status)).inc()
        # access log
        logger.info(f'request method={method} path="{path}" status={status} dur_s={dur:.6f}')


# ======================================================================
# Health/Meta/Metrics
# ======================================================================
@app.get("/livez")
def livez():
    """Liveness: process is up."""
    return {"status": "live"}


@app.get("/readyz")
def readyz():
    """Readiness: model loaded + (optional) drift gating."""
    ok = (model is not None) and bool(feature_names) and bool(target_names)
    mean_psi = (
        LAST_DRIFT["overall"].get("mean_psi") if (LAST_DRIFT and "overall" in LAST_DRIFT) else None
    )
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


@app.get("/healthz")
def healthz():
    """Back-compat health endpoint."""
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/meta")
def meta():
    """Expose training metadata (safe subset)."""
    return {
        "feature_names": feature_names,
        "target_names": target_names,
        "best_estimator_class": metadata.get("best_estimator_class"),
        "preprocess_class": metadata.get("preprocess_class"),
        "cv": metadata.get("cv"),
        "holdout": metadata.get("holdout"),
        "probability": metadata.get("probability"),
    }


@app.get("/metrics")  # Prometheus scrape endpoint
def metrics_prom():
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/metrics-json")  # simple in-memory counters for debug/tests
def metrics_json():
    return _metrics


# ======================================================================
# Inference endpoints
# ======================================================================
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict labels (optionally returns confidence if model supports probas)."""
    _metrics["predict"] += 1
    if model is None:
        raise HTTPException(500, "Model not loaded")

    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.records])
    try:
        X = df[feature_names]
    except KeyError as e:
        raise HTTPException(400, f"Missing or wrong columns: {e}. Expected {feature_names}")

    # keep recent validated rows for drift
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
    """Predict class probabilities (400 if the model lacks predict_proba)."""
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


@app.post("/predict_batched")
async def predict_batched(req: PredictOne):
    """Micro-batched single-row prediction (joins other requests for a few ms)."""
    if model is None or BATCHER is None:
        raise HTTPException(500, "Model not ready")
    row = req.root
    for k in feature_names:
        if k not in row:
            raise HTTPException(400, f"Missing column: {k}")
    pred_id, label, conf = await BATCHER.infer(row)
    return {"prediction_id": pred_id, "prediction_label": label, "prediction_confidence": conf}


# ======================================================================
# Drift endpoint (uses RECENT_WINDOW vs REF_STATS)
# ======================================================================
@app.get("/drift")
def drift():
    if REF_STATS is None:
        raise HTTPException(404, "Reference stats not found. Train to create models/ref_stats.json")
    if len(RECENT_WINDOW) < 30:
        return {"status": "insufficient_data", "n_recent": len(RECENT_WINDOW)}

    df_recent = pd.DataFrame(list(RECENT_WINDOW))
    rep = drift_report(df_recent, REF_STATS)

    # store for readiness & export gauges
    global LAST_DRIFT
    LAST_DRIFT = rep
    mean_psi = rep["overall"].get("mean_psi")
    max_psi = rep["overall"].get("max_psi")
    if mean_psi is not None:
        DRIFT_MEAN_PSI.set(mean_psi)
    if max_psi is not None:
        DRIFT_MAX_PSI.set(max_psi)

    return rep


# ======================================================================
# Explicability endpoint
# ======================================================================
@app.post("/explain_local")
def explain_local(req: PredictOne):
    if model is None:
        raise HTTPException(500, "Model not loaded")
    if len(RECENT_WINDOW) < 40:
        raise HTTPException(503, "Not enough background; send a few dozen predictions first.")

    row = req.root
    for k in feature_names:
        if k not in row:
            raise HTTPException(400, f"Missing column: {k}")

    # background from recent requests
    X_bg = pd.DataFrame(list(RECENT_WINDOW))
    df = pd.DataFrame([row])
    x_row = df[feature_names]

    # local surrogate (as in CLI)
    def _transform(X):
        pre = model.named_steps["preprocess"]
        return X if pre == "passthrough" else pre.transform(X)

    Xb = _transform(X_bg)
    xr = _transform(x_row)

    nn = NearestNeighbors(n_neighbors=min(30, len(Xb))).fit(Xb)
    idx = nn.kneighbors(xr, return_distance=False)[0]
    X_loc = X_bg.iloc[idx]
    y_loc = pd.Series(model.predict(X_loc))

    clf = LogisticRegression(max_iter=1000, multi_class="ovr")
    clf.fit(_transform(X_loc), y_loc)

    pred_id = int(model.predict(x_row)[0])
    pred_label = target_names[pred_id]
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = float(model.predict_proba(x_row)[0, pred_id])
        except Exception:
            proba = None

    coefs = clf.coef_[pred_id]
    stds = _transform(X_loc).std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    contrib = (coefs * stds).tolist()

    # nearest counterfactual in recent window
    y_bg_pred = model.predict(X_bg)
    mask = y_bg_pred != pred_id
    cf_info = None
    if np.any(mask):
        d = pairwise_distances(xr, Xb[mask])[0]
        j = np.argmin(d)
        cf_row = X_bg[mask].iloc[[j]]
        cf_id = int(model.predict(cf_row)[0])
        deltas = (cf_row.iloc[0] - x_row.iloc[0]).to_dict()
        cf_info = {
            "target_id": cf_id,
            "target_label": target_names[cf_id],
            "neighbor_row": cf_row.iloc[0].to_dict(),
            "deltas": {k: float(v) for k, v in deltas.items()},
        }

    return {
        "predicted_id": pred_id,
        "predicted_label": pred_label,
        "predicted_proba": proba,
        "local_surrogate_contrib": dict(zip(feature_names, [float(v) for v in contrib])),
        "counterfactual": cf_info,
    }
