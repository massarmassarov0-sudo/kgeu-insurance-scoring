"""CatBoost без библиотеки catboost: расчёт готовой модели на numpy.

Пакет catboost занимает около 270 МБ, а web-приложению нужен только прогноз уже обученной модели — для сравнения
с итоговой CANN. Деревья и таблицы категорий выгружены в models/catboost_lite.json.gz (src/export_catboost.py);
при выгрузке расчёт сверяется с оригиналом на случайных полисах, сверка повторяется в tests/test_catboost_lite.py.

Как считается прогноз:
    1) числовые признаки → номер интервала (сколько границ ниже значения);
    2) категории и их сочетания → статистика убытков по обучающей выборке (CTR) → номер интервала;
    3) каждое дерево задаёт до 6 вопросов «номер интервала ≥ порога?», ответы — номер листа;
    4) сумма значений листьев всех деревьев = логарифм частоты.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "logDensity"]
CAT = ["Area", "VehBrand", "VehGas", "Region"]
_MASK = 0xFFFFFFFFFFFFFFFF
_MULT = 0x4906BA494954CB65
UNKNOWN_HASH = 0x7FFFFFFF


def _mix(a: int, b: int) -> int:
    return (_MULT * ((a + _MULT * b) & _MASK)) & _MASK


class CatBoostLite:
    def __init__(self, data: Mapping[str, Any]):
        self.num_borders = [np.asarray(b, dtype=np.float32) for b in data["num_borders"]]
        self.cat_hashes: dict[str, int] = data["cat_hashes"]
        self.one_hot = data["one_hot"]              # [индекс категории, [хэши значений]]
        self.projections = data["projections"]      # сочетания категорий и их статистики
        self.tables = {k: {**t, "index": {int(h): i for h, i in t["index"].items()}} for k, t in data["tables"].items()}
        self.ctr_borders = [np.asarray(b, dtype=np.float64) for b in data["ctr_borders"]]
        self.feature = np.asarray(data["split_feature"], dtype=np.int64)     # [деревья, 6]
        self.border = np.asarray(data["split_border"], dtype=np.int64)
        self.xor = np.asarray(data["split_xor"], dtype=np.int64)
        self.used = np.asarray(data["split_used"], dtype=bool)
        self.leaf_start = np.asarray(data["leaf_start"], dtype=np.int64)
        self.leaves = np.asarray(data["leaves"], dtype=np.float64)
        self.scale, self.bias = float(data["scale"]), float(data["bias"])
        self.n_trees = len(self.feature)

    @classmethod
    def load(cls, path: str | Path) -> "CatBoostLite":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls(json.load(f))

    def _ctr(self, ctr: Mapping[str, Any], key: int) -> float:
        table = self.tables[ctr["table"]]
        row = table["index"].get(key)
        good, total = 0.0, 0.0
        if row is not None:
            if ctr["type"] == "Counter":
                good, total = table["total"][row], table["denominator"]
            else:                                   # Borders, два класса: без убытка / с убытком
                zero, one = table["total"][2 * row], table["total"][2 * row + 1]
                good, total = one, zero + one
        return ((good + ctr["prior_num"]) / (total + ctr["prior_denom"]) + ctr["shift"]) * ctr["scale"]

    def _bins(self, num: list[float], cat: list[str]) -> np.ndarray:
        bins = [int((np.float32(v) > b).sum()) for v, b in zip(num, self.num_borders)]
        hashes = [self.cat_hashes.get(c, UNKNOWN_HASH) for c in cat]
        for j, values in self.one_hot:
            bins.append(values.index(hashes[j]) + 1 if hashes[j] in values else 0)
        i = 0
        for p in self.projections:
            key = 0
            for j in p["cats"]:
                key = _mix(key, hashes[j])
            for j, equal, value in p["bins"]:
                key = _mix(key, int(bins[j] == value if equal else bins[j] >= value))
            for ctr in p["ctrs"]:
                bins.append(int((self._ctr(ctr, key) > self.ctr_borders[i]).sum()))
                i += 1
        return np.asarray(bins, dtype=np.int64)

    def log_freq(self, num: list[float], cat: list[str]) -> float:
        b = self._bins(num, cat)
        answers = ((b[self.feature] ^ self.xor) >= self.border) & self.used
        leaf = self.leaf_start + (answers << np.arange(answers.shape[1])).sum(axis=1)
        return self.scale * float(self.leaves[leaf].sum()) + self.bias

    def predict(self, base: Mapping[str, np.ndarray]) -> np.ndarray:
        """Частота убытков в год; base — выход PolicyEncoder.base."""
        n = len(base["DrivAge"])
        return np.exp([self.log_freq([float(base[c][i]) for c in NUM], [str(base[c][i]) for c in CAT])
                       for i in range(n)])
