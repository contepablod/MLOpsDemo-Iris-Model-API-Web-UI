import asyncio

import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager

# Run all tests in this module with an async event loop
pytestmark = pytest.mark.anyio


# 1) /predict_batched happy path (exercises batcher worker)
async def test_predict_batched_success(prepared_app):
    payload = {
        "sepal length (cm)": 5.1,
        "sepal width (cm)": 3.5,
        "petal length (cm)": 1.4,
        "petal width (cm)": 0.2,
    }
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # fire a couple quickly to ensure batching path runs
            r1 = client.post("/predict_batched", json=payload)
            r2 = client.post("/predict_batched", json=payload)
            r1, r2 = await asyncio.gather(r1, r2)
            assert r1.status_code == 200 and r2.status_code == 200
            body = r1.json()
            assert "prediction_label" in body
            # confidence present or null depending on model; both OK
            assert "prediction_confidence" in body


# 2) /predict_batched missing required column -> 400
async def test_predict_batched_missing_column_400(prepared_app):
    bad = {"sepal length (cm)": 6.1}  # missing other features
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/predict_batched", json=bad)
            assert r.status_code == 400


# 3) /metrics-json returns expected counters
async def test_metrics_json(prepared_app):
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/metrics-json")
            assert r.status_code == 200
            data = r.json()
            for k in ["requests", "predict", "predict_proba", "errors", "avg_ms"]:
                assert k in data


# 4) /drift insufficient_data path (<30 recent)
async def test_drift_insufficient_data(prepared_app):
    # Access the app module to clear the recent-window buffer used by /drift
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        # Force the "< 30 rows" path so /drift returns {"status": "insufficient_data"}
        app_module.RECENT_WINDOW.clear()
        assert len(app_module.RECENT_WINDOW) == 0  # belt & suspenders

        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/drift")

            if r.status_code == 404:
                # Reference stats file not present; that’s a valid setup in some envs
                pytest.skip("models/ref_stats.json missing; skipping insufficient-data check.")
            else:
                j = r.json()
                # We forced the insufficient-data branch by clearing the window
                assert j.get("status") == "insufficient_data", f"Unexpected /drift payload: {j}"


# 5) /readyz when no drift computed yet (LAST_DRIFT None)
async def test_readyz_no_drift_gates_false_positive(prepared_app):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        app_module.LAST_DRIFT = None
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/readyz")
            assert r.status_code == 200
            j = r.json()
            # should be "ready" if model is loaded and no drift gating applies
            assert j["model_loaded"] is True
            assert j["drift"]["gated"] is False


# 6) /predict confidence fallback when predict_proba raises -> conf=None branch
async def test_predict_confidence_fallback_to_none(prepared_app, monkeypatch):
    # Replace model with a stub: predict works, predict_proba raises
    from ml_project.src import app as app_module

    class ProbaBoomModel:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)  # always class 0

        def predict_proba(self, X):
            raise RuntimeError("no proba today")

    async with LifespanManager(prepared_app):
        old = app_module.model
        try:
            app_module.model = ProbaBoomModel()
            transport = httpx.ASGITransport(app=prepared_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                payload = {
                    "records": [
                        {
                            "sepal length (cm)": 5.1,
                            "sepal width (cm)": 3.5,
                            "petal length (cm)": 1.4,
                            "petal width (cm)": 0.2,
                        }
                    ]
                }
                r = await client.post("/predict", json=payload)
                assert r.status_code == 200
                out = r.json()
                assert out["results"][0]["prediction_label"]  # label exists
                assert out["results"][0]["prediction_confidence"] is None  # fell back to None
        finally:
            app_module.model = old
