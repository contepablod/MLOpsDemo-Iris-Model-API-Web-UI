# MLOps Demo

End-to-end Iris classifier with cross-validated model selection (SVC with probabilities vs RandomForest), MLflow tracking, FastAPI serving, plots, tests, and CI.

## What’s inside

Training (ml_project/src/train.py)

GridSearchCV (SVC / Calibrated SVC / RandomForest)

Refit by log-loss

Holdout metrics: accuracy, log-loss, Brier, ECE, confusion matrix

Artifacts → models/

best_model.joblib, metadata.json, cv_results.csv

Plots: learning curve, confusion matrix, reliability diagram, confidence histogram

ref_stats.json (reference dists for drift)

MLflow logging

API (ml_project/src/app.py)

GET /healthz, /livez, /readyz, /meta

POST /predict, POST /predict_proba, POST /predict_batched

GET /drift (PSI/KL), readiness gates on mean PSI

Prometheus: GET /metrics (+ /metrics-json for quick counters)

Structured JSON logs

Quality (ml_project/src/quality.py)

Lightweight dataframe validation

Optional Great Expectations (gracefully skipped if not installed)

Explainability (ml_project/src/explain_local.py)

SHAP-free local surrogate explanation; saves models/explain_local.json

Performance path

ONNX export (ml_project/src/onnx_export.py) → models/best_model.onnx

Benchmark (ml_project/src/benchmark.py) sklearn vs onnxruntime

Web UI (webui/)

React + Vite + TypeScript single page

Nginx serves static & proxies /api/* → FastAPI

Docker Compose

api (FastAPI), web (Nginx+UI), mlflow (UI)

CI

.github/workflows/ci.yaml (tests)

.github/workflows/docker.yaml (build/push image)

## Project structure

.
├── ml_project/
│   └── src/
│       ├── train.py                 # train with CV + MLflow + plots
│       ├── app.py                   # FastAPI app (CORS, /predict, /predict_proba, /meta, /metrics)
│       ├── plot_cv.py               # bar chart: best CV score per model family
│       └── plot_svc_heatmap.py      # heatmap over SVC C×gamma
├── models/                          # saved artifacts after training
│   ├── best_model.joblib
│   ├── metadata.json
│   ├── cv_results.csv
│   ├── learning_curve.png
│   ├── confidence_hist.png
│   └── feature_importance.png
├── tests/
│   └── test_data_and_pipeline.py
├── requirements.txt
├── requirements-dev.txt
├── Makefile
├── Dockerfile
└── .github/workflows/ci.yml

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -U pip

# Core (training + API)
pip install -r requirements.txt -r requirements-api.txt

# (optional) dev/test/extras
pip install -r requirements-dev.txt
```

## Training

```
python -m ml_project.src.train
```

Artifacts written to ```models/```:

```best_model.joblib, metadata.json, cv_results.csv```

Plots ```(*.png)```

```ref_stats.json``` (used by ```/drift```)

## Local Run

```
uvicorn ml_project.src.app:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints

GET ```/healthz``` → {"status":"ok","model_loaded":true}

GET ```/livez```, GET ```/readyz```

GET ```/meta```

POST ```/predict```

POST ```/predict_proba``` (400 if model lacks proba)

POST ```/predict_batched``` (single row, internal batching)

GET ```/drift``` (needs ref_stats.json & ≥30 recent requests)

GET ```/metrics``` (Prometheus), GET ```/metrics-json``` (simple JSON counters)

Quick-test:

```
curl -s http://localhost:8000/healthz

curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"sepal length (cm)":5.1,"sepal width (cm)":3.5,"petal length (cm)":1.4,"petal width (cm)":0.2}]}'
```

## Tests & Coverage

```
pytest -vv
```

## MLflow (local)

```
mlflow ui --host 0.0.0.0 --port 5000
```
open http://localhost:5000

## Docker ##

Build & Run:

```
docker compose up -d --build
# api:    http://localhost:8000
# web:    http://localhost:5173        (static UI + /api proxy)
# mlflow: http://localhost:5000
```

Sanity:

```
curl -s http://localhost:8000/healthz
curl -s http://localhost:5173/api/healthz
curl -I  http://localhost:5173/
```

If you change Vite env (UI), rebuild the web image

```
docker compose build --no-cache web && docker compose up -d
```

## Web UI

```
npm ci
npm run dev
```

## License

MIT (or your preferred license).
