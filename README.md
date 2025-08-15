# MLOpsDemo — Iris Model API + Web UI

A compact, end‑to‑end example that trains a scikit‑learn Iris classifier, serves it with FastAPI, exposes Prometheus metrics, checks for input drift, and ships a tiny React/Vite Web UI. It also includes Docker Compose to run the API, the static web app (nginx), and MLflow UI.

---

## Contents

- [Features](#features)
- [Project Layout](#project-layout)
- [Prerequisites](#prerequisites)
- [Quickstart (local)](#quickstart-local)
- [Training](#training)
- [Run the API locally](#run-the-api-locally)
- [API Endpoints](#api-endpoints)
- [Web UI](#web-ui)
  - [Local dev](#local-dev)
  - [Docker/nginx](#dockeringinx)
- [Docker Compose](#docker-compose)
- [MLflow UI](#mlflow-ui)
- [Drift & Readiness](#drift--readiness)
- [Testing & Coverage](#testing--coverage)
- [Makefile targets](#makefile-targets)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)

---

## Features

- **FastAPI** service with `/predict`, `/predict_proba`, `/metrics` (Prometheus), `/healthz`, `/readyz`, `/drift`.
- **Micro‑batching** endpoint `/predict_batched` to collect multiple requests for a few ms for throughput.
- **Drift report** based on PSI & simple stats; readiness can be gated by drift.
- **Prometheus** counters/gauges for requests, predictions, drift metrics.
- **MLflow** tracking UI included (optional).
- **Web UI** (React + Vite) to send predictions and visualize class probabilities.
- **Tests + coverage** via `pytest` and `pytest-cov` with sensible defaults.

---

## Project Layout

```
.
├── docker-compose.yaml
├── Dockerfile              # API image
├── Dockerfile.mlflow       # MLflow UI image
├── Makefile
├── models/                 # trained artifacts (mounted in API container)
│   ├── best_model.joblib
│   ├── metadata.json
│   ├── ref_stats.json
│   └── ... (plots, csv, onnx, etc.)
├── ml_project/
│   ├── src/
│   │   ├── app.py          # FastAPI app
│   │   ├── quality.py      # validation & drift helpers
│   │   ├── train.py        # training script
│   │   └── ...             # (plotting, cli, onnx, etc.)
│   └── data/
│       └── sample_records.csv
├── tests/                  # pytest tests
└── webui/                  # React/Vite single-page app served by nginx
    ├── Dockerfile
    ├── nginx.conf
    ├── index.html
    ├── package.json
    └── src/
        ├── main.tsx
        ├── app.tsx
        ├── api.ts
        └── constants.ts
```

---

## Prerequisites

- **Python** 3.12
- **Node.js** 18+ (Node 20 recommended) for the web UI
- **Docker** + **Docker Compose** (for containerized run)

Create a virtualenv and install deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt            # runtime
pip install -r requirements-dev.txt        # dev/test
```

---

## Quickstart (local)

1) **Train a model** (stores artifacts under `./models`):

```bash
make train
```

2) **Run the API** (hot reload):

```bash
make api     # uvicorn ml_project.src.app:app --reload --port 8000
```

3) **Smoke test**:

```bash
# Health
curl -s http://127.0.0.1:8000/healthz

# Sample predict
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records":[
        {"sepal length (cm)":5.1,"sepal width (cm)":3.5,"petal length (cm)":1.4,"petal width (cm)":0.2}
      ]}' | jq
```

---

## Training

The default grid selects the best scikit‑learn pipeline on a holdout split and writes:

- `models/best_model.joblib`
- `models/metadata.json` (feature/target names)
- `models/ref_stats.json` (reference stats used by drift checks)

Run:

```bash
make train
```

---

## Run the API locally

```bash
make api
# or manually
uvicorn ml_project.src.app:app --reload --port 8000
```

Prometheus metrics:

```bash
curl -s http://127.0.0.1:8000/metrics | head
```

Readiness (gated by health + drift depending on config):

```bash
curl -s http://127.0.0.1:8000/readyz
```

---

## API Endpoints

| Method | Path               | Notes |
|-------:|--------------------|------|
| GET    | `/healthz`         | Liveness probe, model_loaded flag |
| GET    | `/readyz`          | Readiness (may be drift‑gated) |
| POST   | `/predict`         | Batch predict `{records:[IrisRecord,...]}` |
| POST   | `/predict_proba`   | Same input, returns per‑class probabilities |
| POST   | `/predict_batched` | Single row; micro‑batches for throughput |
| GET    | `/metrics`         | Prometheus exposition format |
| GET    | `/drift`           | Stats/PSI report or `"insufficient_data"` |

**IrisRecord JSON** uses the original scikit‑learn column names:

```json
{
  "sepal length (cm)": 5.1,
  "sepal width (cm)": 3.5,
  "petal length (cm)": 1.4,
  "petal width (cm)": 0.2
}
```

---

## Web UI

A minimal React/Vite single‑page app that lets you edit rows, call `/predict` and (if available) visualize `/predict_proba` as bars.

### Local dev

```bash
cd webui
npm ci
# Point the UI at your running API (same origin is fine for dev)
echo 'VITE_API_BASE=http://localhost:8000' > .env.local
echo 'VITE_API_PREFIX=' >> .env.local      # empty = no /api prefix
npm run dev
# open http://localhost:5174 (Vite default)
```

### Docker/nginx

When containerized we normally **reverse‑proxy** the API under `/api` via nginx and have the UI talk to same‑origin:

- `webui/nginx.conf` proxies `/api/` → `api:8000`
- Build the UI with `VITE_API_PREFIX=/api` and empty `VITE_API_BASE` (same origin).

These are already wired in the provided Dockerfile and `docker-compose.yaml`.

---

## Docker Compose

Bring up the full stack (API + Web + MLflow):

```bash
docker compose up --build
# UI:      http://localhost:5173
# API:     http://localhost:8000
# MLflow:  http://localhost:5000
```

Health checks:

```bash
curl -s http://localhost:8000/healthz
curl -s http://localhost:5173/api/healthz
```

> If the second call fails, re‑check that `webui/nginx.conf` contains the `/api/` proxy block and that the UI was built with `VITE_API_PREFIX=/api`.

---

## MLflow UI

Run standalone (outside compose):

```bash
make mlflow-ui
# http://localhost:5000
```

The training script can log runs/metrics to MLflow (see `Dockerfile.mlflow` and `Makefile`).

---

## Drift & Readiness

- The app tracks a **recent window** of rows and can compute **PSI** vs `models/ref_stats.json`.
- `/drift` returns either a full report or `"insufficient_data"` if the window is too small.
- `DRIFT_PSI_THRESHOLD` gates readiness: `/readyz` turns **false** when mean/max PSI exceeds the threshold.

---

## Testing & Coverage

Run the suite:

```bash
make test
```

Coverage settings live in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
addopts = [
  "-vv",
  "--cov=ml_project",
  "--cov-branch",
  "--cov-report=term-missing",
  "--cov-fail-under=90",
]
pythonpath = ["."]

[tool.coverage.run]
source = ["ml_project"]
branch = true
omit = [
  "ml_project/src/train.py",
  "ml_project/src/cli.py",
  "ml_project/src/predict.py",
  "ml_project/src/baseline.py",
  "ml_project/src/plot_*.py",
  "ml_project/src/onnx_export.py",
  "ml_project/src/benchmark.py",
  "ml_project/src/explain_local.py",
]
```

> If you are experimenting locally and want to iterate faster, you can temporarily lower `--cov-fail-under`.

---

## Makefile targets

```bash
make install           # pip install -r requirements.txt
make install-dev       # + dev deps & pre-commit
make train             # train & save artifacts to ./models
make api               # run uvicorn locally
make test              # pytest with coverage
make mlflow-ui         # run MLflow UI on :5000

# Docker/Compose
make docker-build      # build API image
make docker-run        # run API container (bind :8000, mount ./models)
make compose-up        # API + Web + MLflow
make compose-down
make compose-logs
```

---

## Environment variables

- `DRIFT_PSI_THRESHOLD` (default `0.3`) — readiness gate.
- `API_BATCH_MAX` (default `32`) — micro-batch size for `/predict_batched`.
- `API_BATCH_MS` (default `5.0`) — max wait (ms) to fill batch.

In tests, you can set `API_BATCH_MAX=1` and `API_BATCH_MS=0` to flush the worker immediately.

---

## Troubleshooting

- **Port already in use**
  Stop the dev server/containers using the port:
  ```bash
  lsof -i :5173 ; lsof -i :8000
  kill -9 <pid>
  ```

- **UI shows 405/404 from nginx**
  Ensure:
  - `webui/nginx.conf` has a `location /api/ { proxy_pass http://api_upstream; ... }` block.
  - UI build used `VITE_API_PREFIX=/api` (set via `.env.local` for local builds or compose build args).

- **CORS issues in dev**
  Prefer same‑origin (set `VITE_API_BASE=http://localhost:8000` and empty prefix). The API enables CORS permissively, but same origin avoids preflight.

- **Dark vs Light theme**
  The web UI CSS uses `color-scheme: light dark`. If you want a fixed light theme, add `:root { color-scheme: light; }` or set `data-theme="light"` on `<html>`.

---

Happy hacking! 🎉
