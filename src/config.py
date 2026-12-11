"""Загрузка YAML-конфигураций и фиксация seed."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict[str, Any]:
    """Читает YAML-конфиг. Относительный путь считается от корня репозитория."""
    import yaml

    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Путь из конфига → абсолютный путь внутри репозитория."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def set_seed(seed: int) -> None:
    """Фиксирует seed для random, numpy и (если установлен) torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def env_info() -> dict[str, str]:
    """Версии Python и ключевых пакетов — для воспроизводимости экспериментов."""
    import importlib
    import platform

    info = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "sklearn", "statsmodels", "catboost", "torch", "onnx", "onnxruntime", "shap"):
        try:
            info[pkg] = importlib.import_module(pkg).__version__
        except Exception:  # пакет не установлен
            continue
    return info
