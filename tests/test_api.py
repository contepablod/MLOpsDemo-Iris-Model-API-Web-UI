from __future__ import annotations

import httpx
import pytest
from asgi_lifespan import LifespanManager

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
