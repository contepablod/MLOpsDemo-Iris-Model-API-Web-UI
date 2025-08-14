from __future__ import annotations

import json
from pathlib import Path

import pytest
from joblib import dump
from sklearn.datasets import load_iris
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml_project.src.quality import compute_reference_stats


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="session")
def tmp_models_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("models")


@pytest.fixture(scope="session")
def prepared_app(tmp_models_dir):
    # Train a tiny, fast SVC(probability=True) just for tests
    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    feature_names = list(X.columns)
    target_names = list(iris.target_names)

    pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC(probability=True))])
    pipe.fit(X, y)

    model_path = tmp_models_dir / "best_model.joblib"
    meta_path = tmp_models_dir / "metadata.json"
    dump(pipe, model_path)
    meta = {"feature_names": feature_names, "target_names": target_names}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Patch the FastAPI module constants to point at our temp files
    from ml_project.src import app as app_module

    app_module.MODEL_PATH = Path(model_path)
    app_module.META_PATH = Path(meta_path)

    ref_stats = compute_reference_stats(X)
    (tmp_models_dir / "ref_stats.json").write_text(json.dumps(ref_stats), encoding="utf-8")
    return app_module.app  # FastAPI instance
