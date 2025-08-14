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
