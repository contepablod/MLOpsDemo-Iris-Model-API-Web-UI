# tests/test_cov_boosters.py
import httpx
import pytest
from asgi_lifespan import LifespanManager


async def _client(app, **kw):
    transport = httpx.ASGITransport(app=app, **kw)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.mark.anyio
async def test_prometheus_scrape_endpoint(prepared_app):
    """Hit a couple endpoints to generate metrics, then scrape /metrics."""
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            await client.get("/healthz")
            await client.get("/meta")
            r = await client.get("/metrics")
            assert r.status_code == 200
            text = r.text
            # Basic sanity: content type & a well-known metric family name
            assert "http_requests_total" in text
            assert 'path="/healthz"' in text or 'path="/meta"' in text


@pytest.mark.anyio
async def test_predict_confidence_fallback_to_none_in_predict(prepared_app):
    """Force model.predict_proba to raise inside /predict to hit the except branch."""
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        # Monkeypatch predict_proba to raise, keep predict working.
        model = app_module.model
        assert model is not None
        old_pp = getattr(model, "predict_proba", None)

        def boom(_X):
            raise RuntimeError("no proba for you")

        try:
            setattr(model, "predict_proba", boom)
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
                assert r.status_code == 200
                j = r.json()
                assert j["results"][0]["prediction_confidence"] is None
        finally:
            if old_pp is None:
                delattr(model, "predict_proba")
            else:
                setattr(model, "predict_proba", old_pp)


@pytest.mark.anyio
async def test_lifespan_teardown_resets_state(prepared_app):
    """After the lifespan exits,
    the module-level state should be reset (model cleared, batcher stopped)."""
    from ml_project.src import app as app_module

    # Enter/exit lifespan to trigger startup + teardown
    async with LifespanManager(prepared_app):
        # within lifespan the model should be loaded
        assert app_module.model is not None
        assert app_module.feature_names
        assert app_module.target_names

    # After exit, teardown path should have run:
    assert app_module.model is None
    assert app_module.BATCHER is None
    assert app_module.feature_names == []
    assert app_module.target_names == []


@pytest.mark.anyio
async def test_drift_404_when_no_ref(prepared_app):
    from ml_project.src import app as app_module

    async with LifespanManager(prepared_app):
        app_module.REF_STATS = None  # force missing ref stats
        async with await _client(prepared_app) as client:
            r = await client.get("/drift")
            assert r.status_code == 404
