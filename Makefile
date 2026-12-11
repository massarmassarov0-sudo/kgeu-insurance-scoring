.PHONY: install data test api docker-up docker-down evaluate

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
