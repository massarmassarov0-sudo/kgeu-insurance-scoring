FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models \
    LOG_LEVEL=INFO

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# только код инференса, интерфейс и ONNX-модель с параметрами предобработки (без PyTorch и весов экспериментов)
COPY src/__init__.py src/inference.py src/catboost_lite.py src/api.py src/
COPY web/ web/
COPY models/ models/

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
