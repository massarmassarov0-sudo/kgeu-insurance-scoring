import json
from pathlib import Path

import numpy as np

from src.catboost_lite import CatBoostLite
from src.inference import PolicyEncoder


def test_matches_original_catboost():
    """Расчёт на numpy совпадает с библиотекой catboost (эталон сохранён при выгрузке модели)."""
    ref = json.loads(Path("tests/catboost_reference.json").read_text(encoding="utf-8"))
    base = PolicyEncoder.from_dir("models").base([r["policy"] for r in ref])
    freq = CatBoostLite.load("models/catboost_lite.json.gz").predict(base)
    np.testing.assert_allclose(freq, [r["freq"] for r in ref], rtol=1e-6)
