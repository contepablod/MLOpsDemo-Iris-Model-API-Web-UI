import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager


async def _client(app):
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.anyio
async def test_livez(prepared_app):
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            r = await client.get("/livez")
            assert r.status_code == 200
            assert r.json()["status"] == "live"


@pytest.mark.anyio
async def test_predict_500_when_model_not_loaded(prepared_app):
    # Force the module into an "unloaded" state *without* lifespan.
    from ml_project.src import app as app_module

    app_module.model = None
    app_module.BATCHER = None
    app_module.feature_names = []
    app_module.target_names = []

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
    # Ensure both model and batcher are None so the 500 branch triggers before column checks.
    from ml_project.src import app as app_module

    app_module.model = None
    app_module.BATCHER = None
    app_module.feature_names = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]

    async with await _client(prepared_app) as client:
        r = await client.post(
            "/predict_batched",
            json={
                "__root__": {
                    "sepal length (cm)": 5.1,
                    "sepal width (cm)": 3.5,
                    "petal length (cm)": 1.4,
                    "petal width (cm)": 0.2,
                }
            },
        )
        assert r.status_code == 500


@pytest.mark.anyio
async def test_readyz_gated_when_drift_over_threshold(prepared_app):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        app_module.LAST_DRIFT = {"overall": {"mean_psi": app_module.DRIFT_PSI_THRESHOLD + 0.5}}
        async with await _client(prepared_app) as client:
            r = await client.get("/readyz")
            assert r.status_code == 200
            j = r.json()
            assert j["status"] == "not-ready"
            assert j["drift"]["gated"] is True


@pytest.mark.anyio
async def test_predict_proba_400_when_unavailable(prepared_app):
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


@pytest.mark.anyio
async def test_drift_full_report_sets_gauges(prepared_app):
    """Exercise the /drift path that computes a full report and sets Gauges/LAST_DRIFT."""
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        # Build ~40 recent rows near the reference means to ensure enough data
        fns = list(app_module.feature_names)
        assert fns, "feature_names should be set in lifespan"
        assert app_module.REF_STATS is not None, "ref stats should exist during tests"

        row = {k: float(app_module.REF_STATS[k]["mean"]) for k in fns}
        app_module.RECENT_WINDOW.clear()
        app_module.RECENT_WINDOW.extend([row.copy() for _ in range(40)])

        async with await _client(prepared_app) as client:
            r = await client.get("/drift")
            assert r.status_code == 200
            j = r.json()
            assert "overall" in j and "per_feature" in j

            # Check that module state got updated
            assert app_module.LAST_DRIFT is not None


@pytest.mark.anyio
async def test_middleware_exception_branch(prepared_app):
    from ml_project.src import app as app_module

    @app_module.app.get("/_boom")
    def _boom():
        raise RuntimeError("boom")

    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            r = await client.get("/_boom")
            # Starlette returns 500 for unhandled exceptions
            assert r.status_code == 500
