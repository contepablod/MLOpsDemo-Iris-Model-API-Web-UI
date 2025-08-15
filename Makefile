PY ?= python3
PORT ?= 8000

.PHONY: install install-dev train api plot test fmt lint precommit mlflow-ui curl-test

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pre-commit install

train:
	$(PY) -m ml_project.src.train

api:
	uvicorn ml_project.src.app:app --reload --port $(PORT)

plot:
	$(PY) -m ml_project.src.plot_cv
	$(PY) -m ml_project.src.plot_svc_heatmap

mlflow-ui:
	mlflow ui --backend-store-uri mlruns --port 5000

# CLI calls
train-cli:
	$(PY) -m ml_project.src.cli train --config $(CONFIG)

api-cli:
	$(PY) -m ml_project.src.cli api --port $(PORT)

plot-cli:
	$(PY) -m ml_project.src.cli plot

mlflow-ui-cli:
	$(PY) -m ml_project.src.cli mlflow-ui

test:
	pytest -q

fmt:
	ruff --fix .
	black .
	isort .

lint:
	ruff .
	black --check .
	isort --check-only .

curl-test:
	curl -s -X POST http://127.0.0.1:$(PORT)/predict \
	  -H "Content-Type: application/json" \
	  -d '{"records":[{"sepal length (cm)":5.1,"sepal width (cm)":3.5,"petal length (cm)":1.4,"petal width (cm)":0.2},{"sepal length (cm)":6.7,"sepal width (cm)":3.0,"petal length (cm)":5.0,"petal width (cm)":1.7}]}' | jq

prom-scrape:
	curl -s http://127.0.0.1:8000/metrics | head

validate:
	python -m ml_project.src.cli validate --csv data/sample.csv

drift-csv:
	python -m ml_project.src.cli drift-csv --csv data/sample.csv

.PHONY: docker-build docker-run docker-push compose-up compose-down ghcr-login

IMAGE ?= ghcr.io/$(shell echo $(GITHUB_USER) | tr A-Z a-z)/iris-api:local

docker-build:
	docker build -t $(IMAGE) -f Dockerfile .

docker-run:
	docker run --rm -p 8000:8000 -v $$PWD/models:/app/models:ro $(IMAGE)

compose-up:
	docker compose up --build

compose-down:
	docker compose down

ghcr-login:
	@echo "$(GITHUB_TOKEN)" | docker login ghcr.io -u $(GITHUB_USER) --password-stdin

docker-push: docker-build
	docker push $(IMAGE)

# ONNX
.PHONY: onnx-export bench

onnx-export:
	python -m ml_project.src.onnx_export --in models/best_model.joblib --meta models/metadata.json --out models/best_model.onnx

bench: onnx-export
	python -m ml_project.src.benchmark --model models/best_model.joblib --onnx models/best_model.onnx --batches 1 16 128 512 --repeat 200

# Exp
explain-local:
	python -m ml_project.src.explain_local --in ml_project/data/sample_records.csv --row 0

# ==== Web UI / Compose ====
UI_DIR       ?= ml_project/webui
UI_IMAGE     ?= iris-webui:latest
COMPOSE      ?= docker compose

.PHONY: ui-install ui-dev ui-build ui-clean ui-docker-build ui-docker-run \
        compose-up compose-down compose-logs compose-restart

## Install UI deps (node_modules)
ui-install:
	npm --prefix $(UI_DIR) ci

## Run UI in dev mode (Vite, proxies /api -> localhost:8000)
ui-dev: ui-install
	npm --prefix $(UI_DIR) run dev

## Build static UI (dist/)
ui-build: ui-install
	npm --prefix $(UI_DIR) run build

## Remove node_modules and dist
ui-clean:
	rm -rf $(UI_DIR)/node_modules $(UI_DIR)/dist

## Build UI Docker image (served by nginx)
ui-docker-build:
	docker build -t $(UI_IMAGE) $(UI_DIR)

## Run UI container only (port 5173 -> 80)
ui-docker-run: ui-docker-build
	docker run --rm -p 5173:80 --name iris-ui $(UI_IMAGE)

## Compose: API + MLflow (+ UI if defined in docker-compose.yml)
compose-up:
	$(COMPOSE) up --build

compose-down:
	$(COMPOSE) down

compose-logs:
	$(COMPOSE) logs -f

compose-restart:
	$(COMPOSE) down
	$(COMPOSE) up --build -d
