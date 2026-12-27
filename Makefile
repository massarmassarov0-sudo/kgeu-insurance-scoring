.PHONY: reproduce install data test api docker-up docker-down evaluate export app economics

install:
	python -m pip install -r requirements.txt

data:
	python -m src.data --config configs/data.yaml

test:
	pytest

api:
	uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

docker-up:
	docker compose up --build

docker-down:
	docker compose down

evaluate:
	python -m src.evaluate --config configs/evaluate.yaml

export:
	python -m src.export_onnx --config configs/export.yaml

app:
	python -m src.app

economics:
	python -m src.economics

reproduce:
	python -m src.reproduce
