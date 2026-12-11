"""Признаки для моделей. Все параметры препроцессинга считаются только по train.

Три представления одних и тех же данных:
    tree_frame  — для CatBoost: ограниченные числовые признаки + категории как строки;
    glm_matrix  — для GLM (тарифная формула): интервалы + dummy-кодирование с
                  базовым уровнем + логарифмы бонус-малуса и плотности;
    nn_arrays   — для нейросети: стандартизованные числовые признаки + индексы категорий.

Параметры сохраняются в JSON (models/preprocessor.json) и используются web-приложением.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CAT_FEATURES

# Ограничение числовых признаков: редкие крайние значения объединяются с соседними
CLIP = {"VehPower": (4, 12), "VehAge": (0, 20), "DrivAge": (18, 90), "BonusMalus": (50, 150)}

# Интервалы для GLM (по актуарной практике для freMTPL2)
GLM_BINS = {
    "VehAge": ([-1, 0, 10, np.inf], ["0", "1-10", "11+"]),
    "DrivAge": ([0, 20, 25, 30, 40, 50, 70, np.inf], ["18-20", "21-25", "26-30", "31-40", "41-50", "51-70", "71+"]),
}
GLM_VEHPOWER_MAX = 9

# Состав GLM. Area не используется: это интервалы той же плотности населения
# (корреляция Спирмена с Density 0,98), она дублировала бы log(Density).
GLM_FREQ_CATS = ["VehPowerG", "VehAgeG", "DrivAgeG", "VehBrand", "VehGas", "Region"]
GLM_CONT = ["logBonusMalus", "logDensity"]
# Размер убытка от признаков почти не зависит: в первой версии модели (7 факторов)
# значимыми оказались только возрастные группы водителя, их и оставляем.
GLM_SEV_CATS = ["DrivAgeG"]
GLM_SEV_CONT: list[str] = []

NN_NUM = ["VehPower", "VehAge", "DrivAge", "logBonusMalus", "logDensity"]
NN_CAT = CAT_FEATURES  # Area, VehBrand, VehGas, Region


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Общие преобразования без обучаемых параметров."""
    out = pd.DataFrame(index=df.index)
    for col, (lo, hi) in CLIP.items():
        out[col] = df[col].clip(lo, hi).astype(float)
    out["logBonusMalus"] = np.log(out["BonusMalus"])
    out["logDensity"] = np.log(df["Density"].clip(lower=1).astype(float))
    for col in CAT_FEATURES:
        out[col] = df[col].astype(str)
    out["VehPowerG"] = df["VehPower"].clip(upper=GLM_VEHPOWER_MAX).astype(int).astype(str)
    for col, (edges, labels) in GLM_BINS.items():
        out[col + "G"] = pd.cut(df[col], edges, labels=labels).astype(str)
    return out


@dataclass
class Preprocessor:
    num_mean: dict[str, float] = field(default_factory=dict)
    num_std: dict[str, float] = field(default_factory=dict)
    cat_vocab: dict[str, list[str]] = field(default_factory=dict)      # индекс 0 — неизвестное значение
    glm_levels: dict[str, list[str]] = field(default_factory=dict)
    glm_reference: dict[str, str] = field(default_factory=dict)        # базовый уровень тарифа

    # ------------------------------------------------------------------ обучение
    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        b = base_features(train)
        for col in NN_NUM:
            self.num_mean[col] = float(b[col].mean())
            self.num_std[col] = float(b[col].std()) or 1.0
        for col in NN_CAT:
            self.cat_vocab[col] = sorted(b[col].unique().tolist())
        exposure = train["Exposure"]
        for col in sorted(set(GLM_FREQ_CATS) | set(GLM_SEV_CATS)):
            by_level = exposure.groupby(b[col]).sum()
            self.glm_levels[col] = sorted(by_level.index.tolist())
            self.glm_reference[col] = str(by_level.idxmax())  # уровень с наибольшей экспозицией
        return self

    # ------------------------------------------------------------------ представления
    def tree_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        b = base_features(df)
        return b[["VehPower", "VehAge", "DrivAge", "BonusMalus", "logDensity", *CAT_FEATURES]]

    def glm_columns(self, cats: list[str], cont: list[str] = GLM_CONT) -> list[str]:
        cols = ["const", *cont]
        for col in cats:
            cols += [f"{col}={lvl}" for lvl in self.glm_levels[col] if lvl != self.glm_reference[col]]
        return cols

    def glm_matrix(self, df: pd.DataFrame, cats: list[str], cont: list[str] = GLM_CONT) -> pd.DataFrame:
        b = base_features(df)
        parts = {"const": np.ones(len(b)), **{c: b[c].to_numpy() for c in cont}}
        for col in cats:
            for lvl in self.glm_levels[col]:
                if lvl != self.glm_reference[col]:
                    parts[f"{col}={lvl}"] = (b[col] == lvl).to_numpy(dtype=float)
        return pd.DataFrame(parts, index=df.index)[self.glm_columns(cats, cont)]

    def nn_arrays(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        b = base_features(df)
        x_num = np.stack(
            [(b[c].to_numpy() - self.num_mean[c]) / self.num_std[c] for c in NN_NUM], axis=1
        ).astype(np.float32)
        x_cat = np.stack(
            [self._encode(b[c], self.cat_vocab[c]) for c in NN_CAT], axis=1
        ).astype(np.int64)
        return x_num, x_cat

    @staticmethod
    def _encode(values: pd.Series, vocab: list[str]) -> np.ndarray:
        index = {v: i + 1 for i, v in enumerate(vocab)}
        return values.map(index).fillna(0).to_numpy(dtype=np.int64)

    def cat_cardinalities(self) -> list[int]:
        return [len(self.cat_vocab[c]) + 1 for c in NN_CAT]

    # ------------------------------------------------------------------ сохранение
    def save(self, path: str | Path) -> None:
        payload = {"nn_num": NN_NUM, "nn_cat": NN_CAT, "clip": CLIP, **asdict(self)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        fields = {k: payload[k] for k in ("num_mean", "num_std", "cat_vocab", "glm_levels", "glm_reference")}
        return cls(**fields)
