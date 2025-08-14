from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI

pytestmark = pytest.mark.asyncio


async def test_health_and_meta(prepared_app):
    async with LifespanManager(prepared_app):
        # use an ASGI transport instead of app=...
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/healthz")
            assert r.status_code == 200
            assert r.json().get("model_loaded") is True

            r = await client.get("/meta")
            assert r.status_code == 200
            data = r.json()
            assert "feature_names" in data and "target_names" in data


async def test_predict_and_proba(prepared_app):
    payload = {
        "records": [
            {
                "sepal length (cm)": 5.1,
                "sepal width (cm)": 3.5,
                "petal length (cm)": 1.4,
                "petal width (cm)": 0.2,
            },
            {
                "sepal length (cm)": 6.7,
                "sepal width (cm)": 3.0,
                "petal length (cm)": 5.0,
                "petal width (cm)": 1.7,
            },
        ]
    }
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # /predict returns labels + non-null confidence (because model has predict_proba)
            r = await client.post("/predict", json=payload)
            assert r.status_code == 200
            out = r.json()["results"]
            assert len(out) == 2
            assert all("prediction_label" in item for item in out)
            # confidence should be present and between 0 and 1
            for item in out:
                assert item["prediction_confidence"] is not None
                assert 0 <= item["prediction_confidence"] <= 1

            # /predict_proba returns full vectors summing ~1
            r = await client.post("/predict_proba", json=payload)
            assert r.status_code == 200
            out = r.json()["results"]
            for item in out:
                probs = list(item["probabilities"].values())
                assert pytest.approx(sum(probs), rel=1e-6) == 1.0


async def test_bad_request(prepared_app):
    # Missing a required column -> 400
    bad_payload = {"records": [{"sepal length (cm)": 5.1}]}
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post("/predict", json=bad_payload)
            assert r.status_code == 422
            body = r.json()
            assert isinstance(body.get("detail"), list)
            # at least one error mentions a missing field
            assert any("missing" in (e.get("type") or "") for e in body["detail"])


async def test_metrics_and_no_predict_proba(prepared_app):
    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # cover /metrics
            r = await client.get("/metrics-json")
            assert r.status_code == 200
            assert "requests" in r.json()

            # Patch the model to lack predict_proba → exercise 400 branch in /predict_proba
            from ml_project.src import app as app_module

            class NoProbaModel:
                def predict(self, X):
                    # return class 0 for all rows
                    return np.zeros(len(X), dtype=int)

            old_model = app_module.model
            try:
                app_module.model = NoProbaModel()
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
                r = await client.post("/predict_proba", json=payload)
                assert r.status_code == 400
                assert "does not support predict_proba" in r.json()["detail"]
            finally:
                app_module.model = old_model


async def test_startup_missing_artifacts():
    # Use a fresh FastAPI instance wired to the same lifespan, but point to non-existent files
    from ml_project.src import app as app_module

    old_model_path, old_meta_path = app_module.MODEL_PATH, app_module.META_PATH
    try:
        app_module.MODEL_PATH = Path("does_not_exist.joblib")
        app_module.META_PATH = Path("does_not_exist.json")
        bad_app = FastAPI(lifespan=app_module.lifespan)
        with pytest.raises(RuntimeError):
            async with LifespanManager(bad_app):
                pass
    finally:
        app_module.MODEL_PATH = old_model_path
        app_module.META_PATH = old_meta_path


async def test_predict_missing_columns_400(prepared_app):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Force a KeyError by lying about required feature_names
            original_features = list(app_module.feature_names)
            try:
                app_module.feature_names = original_features + ["bogus"]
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
                assert r.status_code == 400
                assert "Expected" in r.json()["detail"]
            finally:
                app_module.feature_names = original_features


async def test_middleware_errors_counter(prepared_app):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # read current error count
            m1 = (await client.get("/metrics-json")).json()
            start_errors = m1.get("errors", 0)

            class BoomModel:
                def predict(self, X):
                    raise RuntimeError("boom")  # triggers 500 in route -> middleware except path

                def predict_proba(self, X):
                    # not used, but keeps attr present if route checks
                    return np.zeros((len(X), len(app_module.target_names)))

            old_model = app_module.model
            try:
                app_module.model = BoomModel()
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
                assert r.status_code == 500
            finally:
                app_module.model = old_model

            m2 = (await client.get("/metrics-json")).json()
            assert m2.get("errors", 0) == start_errors + 1


async def test_prometheus_and_readiness(prepared_app):
    from httpx import ASGITransport

    async with LifespanManager(prepared_app):
        transport = ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/livez")).status_code == 200
            assert (await client.get("/readyz")).json()["model_loaded"] is True
            r = await client.get("/metrics-json")
            assert r.status_code == 200
            body = r.json()
            assert "requests" in body and "predict" in body


async def test_drift_endpoint(prepared_app):
    # generate a few requests to fill the window
    from httpx import ASGITransport

    async with LifespanManager(prepared_app):
        transport = ASGITransport(app=prepared_app)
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
            for _ in range(40):
                await client.post("/predict", json=payload)
            r = await client.get("/drift")
            assert r.status_code == 200
            body = r.json()
            assert "per_feature" in body and "overall" in body


async def test_readiness_gates_on_drift(prepared_app, monkeypatch):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        transport = httpx.ASGITransport(app=prepared_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Ensure we have a LAST_DRIFT and force a high mean_psi
            app_module.LAST_DRIFT = {"overall": {"mean_psi": 0.99, "max_psi": 0.99}}
            # Gate at 0.3 (default)
            r = await client.get("/readyz")
            body = r.json()
            assert body["status"] == "not-ready"
            assert body["drift"]["gated"] is True
