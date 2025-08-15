import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager


async def _client(app):
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.anyio
async def test_livez(prepared_app):
    # Simple liveness route
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            r = await client.get("/livez")
            assert r.status_code == 200
            assert r.json()["status"] == "live"


@pytest.mark.anyio
async def test_predict_500_when_model_not_loaded(prepared_app):
    # Call without LifespanManager -> model stays None -> 500 path
    async with await _client(prepared_app) as client:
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


@pytest.mark.anyio
async def test_predict_batched_500_when_not_ready(prepared_app):
    # /predict_batched also returns 500 when model/batcher not started
    async with await _client(prepared_app) as client:
        r = await client.post("/predict_batched", json={"__root__": {}})
        assert r.status_code == 500


@pytest.mark.anyio
async def test_readyz_gated_when_drift_over_threshold(prepared_app):
    # Force LAST_DRIFT to a high PSI and check gate flips to not-ready
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        # Simulate a precomputed drift report with large mean_psi
        app_module.LAST_DRIFT = {"overall": {"mean_psi": app_module.DRIFT_PSI_THRESHOLD + 0.5}}

        async with await _client(prepared_app) as client:
            r = await client.get("/readyz")
            assert r.status_code == 200
            j = r.json()
            assert j["status"] == "not-ready"
            assert j["drift"]["gated"] is True
            assert j["drift"]["mean_psi"] >= app_module.DRIFT_PSI_THRESHOLD


@pytest.mark.anyio
async def test_predict_proba_400_when_unavailable(prepared_app):
    # Swap model with one that lacks predict_proba to hit 400 branch
    from ml_project.src import app as app_module

    class NoProbaModel:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    async with LifespanManager(prepared_app):
        old = app_module.model
        try:
            app_module.model = NoProbaModel()
            async with await _client(prepared_app) as client:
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
        finally:
            app_module.model = old
