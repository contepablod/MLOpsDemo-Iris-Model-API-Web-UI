import httpx
import pytest
from asgi_lifespan import LifespanManager


async def _client(app):
    tr = httpx.ASGITransport(app=app)
    # Short timeout so we don’t hang the test runner forever
    return httpx.AsyncClient(transport=tr, base_url="http://test", timeout=2.0)


@pytest.mark.anyio
async def test_options_preflight_covers_cors(prepared_app):
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            # Preflight to exercise CORS middleware branch
            r = await client.options(
                "/predict",
                headers={
                    "Origin": "http://localhost",
                    "Access-Control-Request-Method": "POST",
                },
            )
            # Starlette/uvicorn may return 200 or 204 depending on stack
            assert r.status_code in (200, 204)


@pytest.mark.anyio
async def test_method_not_allowed_405(prepared_app):
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            # GET on a POST-only endpoint -> 405; also hits error-handling/mw path
            r = await client.get("/predict")
            assert r.status_code == 405


@pytest.mark.anyio
async def test_predict_batched_without_predict_proba_sets_conf_none(prepared_app):
    from ml_project.src import app as app_module

    class DummyNoProbaModel:
        def predict(self, X):
            import numpy as np

            return np.zeros(len(X), dtype=int)

    async with LifespanManager(prepared_app):
        assert app_module.BATCHER is not None
        old = app_module.model
        app_module.model = DummyNoProbaModel()
        try:
            async with await _client(prepared_app) as client:
                fns = list(app_module.feature_names)
                # Make sure keys exactly match feature_names to avoid KeyError
                row = {fns[0]: 5.1, fns[1]: 3.5, fns[2]: 1.4, fns[3]: 0.2}

                try:
                    r = await client.post("/predict_batched", json=row)
                except httpx.ReadTimeout:
                    # If timed out, surface the worker error (if any) for debugging
                    task = getattr(app_module.BATCHER, "task", None)
                    if task and task.done():
                        task.result()  # will raise the original exception
                    pytest.fail("predict_batched timed out (worker likely crashed)")

                assert r.status_code == 200
                j = r.json()
                assert j["prediction_confidence"] is None
                assert j["prediction_label"] == app_module.target_names[0]
        finally:
            app_module.model = old


@pytest.mark.anyio
async def test_predict_wrong_payload_400(prepared_app):
    async with LifespanManager(prepared_app):
        async with await _client(prepared_app) as client:
            # Missing expected keys -> FastAPI validation 422 or your 400-handling branch
            r = await client.post("/predict", json={"records": [{"foo": 1}]})
            assert r.status_code in (400, 422)
