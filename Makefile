# ========= Vars =========
PY       ?= python3
PORT     ?= 8000
COMPOSE  ?= docker compose

# Container images
IMAGE    ?= ghcr.io/$(shell echo $(GITHUB_USER) | tr A-Z a-z)/iris-api:local
UI_DIR   ?= webui
UI_IMAGE ?= iris-webui:latest

# ========= Phony =========
.PHONY: install install-dev train api plot test fmt lint precommit mlflow-ui \
        train-cli api-cli plot-cli mlflow-ui-cli \
        curl-test prom-scrape validate drift-csv \
        docker-build docker-run docker-push ghcr-login \
        onnx-export bench explain-local \
        ui-install ui-dev ui-build ui-clean ui-docker-build ui-docker-run \
        compose-up compose-down compose-logs compose-restart

# ========= Python app =========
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

# CLI wrappers
train-cli:
	$(PY) -m ml_project.src.cli train --config $(CONFIG)

api-cli:
	$(PY) -m ml_project.src.cli api --port $(PORT)

plot-cli:
	$(PY) -m ml_project.src.cli plot

mlflow-ui-cli:
	$(PY) -m ml_project.src.cli mlflow-ui

test:
	pytest -vv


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
	curl -s http://127.0.0.1:$(PORT)/metrics | head

validate:
	python -m ml_project.src.cli validate --csv data/sample.csv

drift-csv:
	python -m ml_project.src.cli drift-csv --csv data/sample.csv

# ========= Docker (API image) =========
docker-build:
	docker build -t $(IMAGE) -f Dockerfile .

docker-run:
	docker run --rm -p 8000:8000 -v $$PWD/models:/app/models:ro $(IMAGE)

ghcr-login:
	@echo "$(GITHUB_TOKEN)" | docker login ghcr.io -u $(GITHUB_USER) --password-stdin

docker-push: docker-build
	docker push $(IMAGE)

# ========= ONNX / Bench =========
onnx-export:
	python -m ml_project.src.onnx_export --in models/best_model.joblib --meta models/metadata.json --out models/best_model.onnx

bench: onnx-export
	python -m ml_project.src.benchmark --model models/best_model.joblib --onnx models/best_model.onnx --batches 1 16 128 512 --repeat 200

# ========= Explainability (local surrogate) =========
explain-local:
	python -m ml_project.src.explain_local --in ml_project/data/sample_records.csv --row 0

# ========= Web UI (React + Vite) =========
ui-install:
	npm --prefix $(UI_DIR) ci

ui-dev: ui-install
	npm --prefix $(UI_DIR) run dev

ui-build: ui-install
	npm --prefix $(UI_DIR) run build

ui-clean:
	rm -rf $(UI_DIR)/node_modules $(UI_DIR)/dist

ui-docker-build:
	docker build -t $(UI_IMAGE) $(UI_DIR)

ui-docker-run: ui-docker-build
	docker run --rm -p 5173:80 --name iris-ui $(UI_IMAGE)

# ========= Compose (API + MLflow + Web UI) =========
compose-up:
	$(COMPOSE) up --build

compose-down:
	$(COMPOSE) down

compose-logs:
	$(COMPOSE) logs -f

compose-restart:
	$(COMPOSE) down
	$(COMPOSE) up --build -d
