"""Web-сервис скоринга риска. Инференс выполняется через ONNX Runtime."""

from __future__ import annotations

from fastapi import FastAPI

from src import __version__

app = FastAPI(title="Скоринг риска в автостраховании", version=__version__)


@app.get("/health")
def health() -> dict[str, object]:
    """Состояние сервиса."""
    return {"status": "ok", "version": __version__, "model_loaded": False}
