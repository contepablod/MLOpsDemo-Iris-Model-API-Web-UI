import httpx
import numpy as np
import pytest
from asgi_lifespan import LifespanManager
from sklearn.datasets import load_iris

from ml_project.src.quality import compute_reference_stats


async def _client(app, *, raise_app_exceptions=True):
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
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
    from ml_project.src import app as app_module

    app_module.model = None
    app_module.BATCHER = None
    # populate feature_names so the code path checks readiness first (500) not missing columns (400)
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
    """Drive /drift with enough recent data and a matching REF_STATS."""
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        # Build REF_STATS that exactly matches the model's feature_names
        iris = load_iris(as_frame=True)
        X = iris.data.copy()
        assert list(X.columns) == list(app_module.feature_names)

        app_module.REF_STATS = compute_reference_stats(X)

        # Fill RECENT_WINDOW with ~40 rows so /drift computes a full report
        app_module.RECENT_WINDOW.clear()
        app_module.RECENT_WINDOW.extend(X.sample(40, random_state=0).to_dict(orient="records"))

        async with await _client(prepared_app) as client:
            r = await client.get("/drift")
            assert r.status_code == 200
            j = r.json()
            assert "overall" in j and "per_feature" in j
            # module state updated
            assert app_module.LAST_DRIFT is not None


@pytest.mark.anyio
async def test_middleware_exception_branch(prepared_app):
    from ml_project.src import app as app_module

    @app_module.app.get("/_boom")
    def _boom():
        # an unhandled exception that should result in a 500,
        # and exercise the middleware error path.
        raise RuntimeError("boom")

    async with LifespanManager(prepared_app):
        # IMPORTANT: don't let the exception bubble into pytest
        async with await _client(prepared_app, raise_app_exceptions=False) as client:
            r = await client.get("/_boom")
            assert r.status_code == 500

            # also read JSON metrics to tick that branch after an error
            r2 = await client.get("/metrics-json")
            assert r2.status_code == 200
            assert r2.json().get("errors", 0) >= 1


@pytest.mark.anyio
async def test_meta_fields(prepared_app):
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            r = await client.get("/meta")
            j = r.json()
            for k in (
                "feature_names",
                "target_names",
                "best_estimator_class",
                "preprocess_class",
                "cv",
                "holdout",
                "probability",
            ):
                assert k in j
