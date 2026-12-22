"""Инференс через ONNX Runtime: признаки полиса → частота убытков.

Модуль не зависит от pandas и PyTorch (в Docker-образе только numpy и onnxruntime).
Предобработка повторяет src/features.py и читает параметры, подобранные на train,
из models/preprocessor.json; соответствие проверяется автотестом и при экспорте.

Входы ONNX-модели:
    x_num  float32 [batch, 5]   — стандартизованные VehPower, VehAge, DrivAge, log(BonusMalus), log(Density);
    x_cat  int64   [batch, 4]   — индексы Area, VehBrand, VehGas, Region в словаре (0 — неизвестное значение);
    x_glm  float32 [batch, 48]  — строка матрицы тарифной формулы (константа, логарифмы, dummy-признаки).
Выходы:
    log_freq     float32 [batch]     — логарифм ожидаемой частоты убытков в год;
    freq         float32 [batch]     — ожидаемая частота убытков в год (ансамбль);
    member_freq  float32 [batch, K]  — частота по каждой сети ансамбля.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.catboost_lite import CatBoostLite

NUM_FEATURES = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CAT_FEATURES = ["Area", "VehBrand", "VehGas", "Region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

# Интервалы тарифной формулы — как в src/features.py (GLM_BINS, GLM_VEHPOWER_MAX)
GLM_BINS = {
    "VehAge": ([-1, 0, 10, np.inf], ["0", "1-10", "11+"]),
    "DrivAge": ([0, 20, 25, 30, 40, 50, 70, np.inf], ["18-20", "21-25", "26-30", "31-40", "41-50", "51-70", "71+"]),
}
GLM_VEHPOWER_MAX = 9

# Допустимые значения входа (проверка в API): диапазоны шире, чем ограничение CLIP при обучении
VALID_RANGES = {"VehPower": (1, 30), "VehAge": (0, 100), "DrivAge": (18, 100), "BonusMalus": (50, 350),
                "Density": (1, 100000)}


class PolicyEncoder:
    """Признаки полиса → входы ONNX-модели. Параметры — из models/preprocessor.json."""

    def __init__(self, preprocessor: Mapping[str, Any], glm_columns: list[str]):
        self.clip = {k: tuple(v) for k, v in preprocessor["clip"].items()}
        self.nn_num = list(preprocessor["nn_num"])
        self.nn_cat = list(preprocessor["nn_cat"])
        self.num_mean = preprocessor["num_mean"]
        self.num_std = preprocessor["num_std"]
        self.cat_index = {c: {v: i + 1 for i, v in enumerate(vocab)} for c, vocab in preprocessor["cat_vocab"].items()}
        self.cat_vocab = preprocessor["cat_vocab"]
        self.glm_columns = list(glm_columns)

    @classmethod
    def from_dir(cls, models_dir: str | Path = "models") -> "PolicyEncoder":
        d = Path(models_dir)
        prep = json.loads((d / "preprocessor.json").read_text(encoding="utf-8"))
        glm = json.loads((d / "glm_freq.json").read_text(encoding="utf-8"))
        return cls(prep, glm["columns"])

    # ------------------------------------------------------------------ признаки
    def base(self, policies: Iterable[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        """Общие преобразования (как features.base_features)."""
        rows = list(policies)
        raw = {c: np.array([float(r[c]) for r in rows]) for c in NUM_FEATURES}
        b: dict[str, np.ndarray] = {}
        for col, (lo, hi) in self.clip.items():
            b[col] = np.clip(raw[col], lo, hi)
        b["logBonusMalus"] = np.log(b["BonusMalus"])
        b["logDensity"] = np.log(np.maximum(raw["Density"], 1.0))
        for col in CAT_FEATURES:
            b[col] = np.array([str(r[col]).strip("'\" ") for r in rows], dtype=object)
        b["VehPowerG"] = np.minimum(raw["VehPower"], GLM_VEHPOWER_MAX).astype(int).astype(str).astype(object)
        for col, (edges, labels) in GLM_BINS.items():
            idx = np.digitize(raw[col], edges[1:-1], right=True)    # интервалы (a, b], как pd.cut
            b[col + "G"] = np.asarray(labels, dtype=object)[idx]
        return b

    def encode(self, policies: Iterable[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        b = self.base(policies)
        n = len(b["BonusMalus"])
        x_num = np.stack([(b[c] - self.num_mean[c]) / self.num_std[c] for c in self.nn_num], axis=1).astype(np.float32)
        x_cat = np.stack([np.array([self.cat_index[c].get(v, 0) for v in b[c]], dtype=np.int64) for c in self.nn_cat], axis=1)
        x_glm = np.empty((n, len(self.glm_columns)), dtype=np.float64)
        for j, name in enumerate(self.glm_columns):
            if name == "const":
                x_glm[:, j] = 1.0
            elif "=" in name:
                col, lvl = name.split("=", 1)
                x_glm[:, j] = b[col] == lvl
            else:
                x_glm[:, j] = b[name]
        return {"x_num": x_num, "x_cat": x_cat.reshape(n, len(self.nn_cat)), "x_glm": x_glm}


def validate_policy(policy: Mapping[str, Any], cat_vocab: Mapping[str, list[str]] | None = None) -> list[str]:
    """Список ошибок во входных данных полиса (пустой — всё в порядке)."""
    errors = []
    for c in NUM_FEATURES:
        if c not in policy or policy[c] is None or policy[c] == "":
            errors.append(f"не указан признак {c}")
            continue
        try:
            v = float(policy[c])
        except (TypeError, ValueError):
            errors.append(f"{c}: ожидается число, получено {policy[c]!r}")
            continue
        lo, hi = VALID_RANGES[c]
        if not (lo <= v <= hi) or not np.isfinite(v):
            errors.append(f"{c} = {v:g} вне допустимого диапазона [{lo}, {hi}]")
    for c in CAT_FEATURES:
        if c not in policy or policy[c] in (None, ""):
            errors.append(f"не указан признак {c}")
        elif cat_vocab is not None and str(policy[c]) not in cat_vocab[c]:
            errors.append(f"{c} = {policy[c]!r}: неизвестное значение, допустимы {', '.join(cat_vocab[c])}")
    return errors


class FrequencyModel:
    """ONNX-модель частоты убытков вместе с предобработкой."""

    def __init__(self, models_dir: str | Path = "models", model_file: str = "model.onnx",
                 providers: list[str] | None = None, intra_op_threads: int | None = None):
        import onnxruntime as ort

        self.models_dir = Path(models_dir)
        path = self.models_dir / model_file
        if not path.exists():
            raise FileNotFoundError(f"ONNX-модель не найдена: {path}")
        options = ort.SessionOptions()
        if intra_op_threads:
            options.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(str(path), options, providers=providers or ["CPUExecutionProvider"])
        self.encoder = PolicyEncoder.from_dir(self.models_dir)
        glm = json.loads((self.models_dir / "glm_freq.json").read_text(encoding="utf-8"))
        self.glm_params = np.asarray(glm["params"], dtype=np.float64)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.metadata = {k: (json.loads(v) if v.startswith(("[", "{")) else v) for k, v in meta.items()}

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        feed = {"x_num": inputs["x_num"], "x_cat": inputs["x_cat"], "x_glm": inputs["x_glm"].astype(np.float32)}
        feed = {i.name: feed[i.name] for i in self.session.get_inputs()}   # у MLP без формулы нет входа x_glm
        names = [o.name for o in self.session.get_outputs()]
        return dict(zip(names, self.session.run(None, feed)))

    def predict(self, policies: Iterable[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        """Частота убытков в год по итоговой модели и по тарифной формуле (для объяснения)."""
        t0 = time.perf_counter()
        x = self.encoder.encode(policies)
        out = self.run(x)
        glm_freq = np.exp(x["x_glm"] @ self.glm_params)
        return {"freq": out["freq"].astype(float), "log_freq": out["log_freq"].astype(float),
                "member_freq": out["member_freq"].astype(float), "glm_freq": glm_freq,
                "correction": out["freq"].astype(float) / glm_freq, "inputs": x,
                "inference_ms": (time.perf_counter() - t0) * 1000}


# --------------------------------------------------------------------------- демонстрация из терминала

DEMO_POLICIES = [
    {"VehPower": 6, "VehAge": 2, "DrivAge": 45, "BonusMalus": 50, "Density": 800,
     "Area": "C", "VehBrand": "B12", "VehGas": "Diesel", "Region": "R24"},
    {"VehPower": 7, "VehAge": 10, "DrivAge": 20, "BonusMalus": 100, "Density": 5000,
     "Area": "E", "VehBrand": "B1", "VehGas": "Regular", "Region": "R11"},
    {"VehPower": 5, "VehAge": 12, "DrivAge": 70, "BonusMalus": 76, "Density": 300,
     "Area": "B", "VehBrand": "B2", "VehGas": "Regular", "Region": "R82"},
]


def age_group(age: float) -> str:
    edges, labels = GLM_BINS["DrivAge"]
    return labels[int(np.digitize(age, edges[1:-1], right=True))]


# Типичный полис портфеля — точка отсчёта для объяснений: «прогноз выше типичного в N раз, потому что …».
# Самые частые значения: максимальная скидка BM 50, возраст 45, бензин, марка B1, регион R24 (Центр).
REFERENCE_POLICY = {"VehPower": 6, "VehAge": 6, "DrivAge": 45, "BonusMalus": 50, "Density": 400,
                    "Area": "C", "VehBrand": "B1", "VehGas": "Regular", "Region": "R24"}
FACTOR_GROUPS = {"logBonusMalus": "BonusMalus", "logDensity": "Density", "VehPowerG": "VehPower",
                 "VehAgeG": "VehAge", "DrivAgeG": "DrivAge", "VehBrand": "VehBrand", "VehGas": "VehGas",
                 "Region": "Region"}


def risk_level(score: int) -> str:
    return "низкий" if score < 40 else "средний" if score < 80 else "повышенный" if score < 95 else "высокий"


def _card(fm: FrequencyModel) -> tuple[dict, dict]:
    """model_card.json и severity.json читаются один раз и кэшируются в объекте модели."""
    if not hasattr(fm, "_card_cache"):
        card = json.loads((fm.models_dir / "model_card.json").read_text(encoding="utf-8"))
        sev = json.loads((fm.models_dir / "severity.json").read_text(encoding="utf-8"))
        fm._card_cache = (card, sev)
    return fm._card_cache


def formula_factors(fm: FrequencyModel, policies: list[Mapping[str, Any]]) -> tuple[float, list[dict[str, float]]]:
    """Тарифная формула как произведение: база (эталонный полис) × множитель каждого признака.

    Множитель признака = exp(Σ βⱼ·(xⱼ − xⱼ эталона)) по столбцам этого признака; произведение базы и всех
    множителей в точности равно частоте по формуле."""
    cols = fm.encoder.glm_columns
    x = fm.encoder.encode(policies)["x_glm"]
    if not hasattr(fm, "_ref_cache"):
        ref = fm.encoder.encode([REFERENCE_POLICY])["x_glm"][0]
        fm._ref_cache = (ref, float(np.exp(ref @ fm.glm_params)))
    ref, base = fm._ref_cache
    out = []
    for row in x:
        contrib = (row - ref) * fm.glm_params
        mult = {}
        for j, name in enumerate(cols):
            g = FACTOR_GROUPS.get(name.split("=", 1)[0])
            if g:
                mult[g] = mult.get(g, 0.0) + contrib[j]
        out.append({g: float(np.exp(v)) for g, v in mult.items()})
    return base, out


def explain(fm: FrequencyModel, policies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Прогноз и его разложение для показа: формула × поправка сети, риск-скор, вероятности числа аварий,
    чистая премия с диапазоном (разброс сетей ансамбля)."""
    r = fm.predict(policies)
    card, sev = _card(fm)
    quantiles = np.asarray(card["risk_score_quantiles"])
    by_age = sev.get("credibility", {}).get("by_age", {})
    base, factors = formula_factors(fm, policies)
    out = []
    for i, p in enumerate(policies):
        claim = by_age.get(age_group(float(p["DrivAge"])), sev["mean_claim"])
        lam = float(r["freq"][i])
        members = r["member_freq"][i].tolist()
        score = int(np.clip(np.searchsorted(quantiles, lam) - 1, 0, 100))
        p0, p1 = float(np.exp(-lam)), float(lam * np.exp(-lam))
        out.append({
            "freq": lam, "glm_freq": float(r["glm_freq"][i]), "correction": float(r["correction"][i]),
            "members": members, "risk_score": score, "risk_level": risk_level(score),
            "p_claims": {"0": p0, "1": p1, "2+": max(0.0, 1 - p0 - p1)},
            "mean_claim": claim, "premium": lam * claim,
            "premium_low": min(members) * claim, "premium_high": max(members) * claim,
            "formula_base": base, "formula_factors": factors[i],
        })
    return out


# --------------------------------------------------------------------------- четыре модели и объяснение для сотрудника

PORTFOLIO_FREQ = 0.0739   # средняя частота убытков на полис-год по train (474 899 полисов)

# Безаварийная «лестница» французского бонус-малуса: каждый год без аварий ×0,95 с отбрасыванием дробной части
# коэффициента до сотых, от 100 (первый полис) до 50; авария умножает коэффициент на 1,25.
BM_LADDER = (100, 95, 90, 85, 80, 76, 72, 68, 64, 60, 57, 54, 51, 50)

# Порядок — от простой модели к итоговой, так же стоят карточки на вкладке «Сравнение моделей»
# specs — параметры из configs/baseline.yaml, configs/train.yaml и reports/experiments_table.csv
MODELS = {
    "glm": {"name": "GLM Пуассона", "short": "Формула", "kind": "тарифная формула",
            "about": "Обобщённая линейная модель: базовая частота умножается на коэффициент каждого признака.",
            "specs": [["Архитектура", "линейная, лог-связь"], ["Параметры", "48 коэффициентов"],
                      ["Признаки", "интервалы, one-hot, log BM, log плотности"],
                      ["Функция потерь", "Пуассон"], ["Обучение", "максимум правдоподобия"],
                      ["Расчёт", "numpy"]]},
    "mlp": {"name": "MLP", "short": "MLP", "kind": "полносвязная нейросеть",
            "about": "Учится с нуля только на данных, тарифную формулу не использует.",
            "specs": [["Архитектура", "50 → 64 → 32 → 1, ReLU, ансамбль 3 сетей"], ["Параметры", "3 × 5 377"],
                      ["Признаки", "5 чисел, категории one-hot"],
                      ["Функция потерь", "Пуассон"], ["Обучение", "AdamW, lr 0,002, batch 2048"],
                      ["Расчёт", "ONNX Runtime"]]},
    "catboost": {"name": "CatBoost", "short": "CatBoost", "kind": "градиентный бустинг",
                 "about": "Деревья решений строятся по очереди, каждое исправляет ошибки предыдущих.",
                 "specs": [["Архитектура", "симметричные деревья, глубина до 6"], ["Параметры", "764 дерева"],
                           ["Признаки", "5 чисел, категории через статистики (CTR)"],
                           ["Функция потерь", "Пуассон"], ["Обучение", "бустинг, lr 0,05, L2 3"],
                           ["Расчёт", "numpy"]]},
    "cann": {"name": "CANN", "short": "CANN", "kind": "GLM + нейросеть",
             "about": "Берёт прогноз тарифной формулы, а нейросеть умножает его на свою поправку.",
             "specs": [["Архитектура", "GLM + MLP 99 → 64 → 1, ReLU, dropout 0,44, ансамбль 3 сетей"],
                       ["Параметры", "3 × 9 967"],
                       ["Признаки", "5 чисел + PLE до 94 интервалов, эмбеддинги категорий"],
                       ["Функция потерь", "Пуассон"], ["Обучение", "AdamW, lr 0,002, batch 2048"],
                       ["Расчёт", "ONNX Runtime"]]},
}

# Признаки, которые «убираются» по очереди при объяснении; плотность и зона связаны (ρ = 0,98) — меняются вместе
EFFECT_GROUPS = {"BonusMalus": ["BonusMalus"], "DrivAge": ["DrivAge"], "VehPower": ["VehPower"],
                 "VehAge": ["VehAge"], "Density": ["Density", "Area"], "VehBrand": ["VehBrand"],
                 "VehGas": ["VehGas"], "Region": ["Region"]}


def bm_group(bm: float) -> str:
    return ("50" if bm <= 50 else "51-70" if bm <= 70 else "71-90" if bm <= 90 else "91-100" if bm <= 100
            else "101-125" if bm <= 125 else "126+")


def bm_note(bm: float) -> str:
    """Что значение бонус-малуса говорит об истории водителя."""
    b = round(bm)
    if b == 100:
        return "первый полис"
    if b > 100:
        return "были аварии"
    if b == 50:
        return "максимальная скидка"
    if b in BM_LADDER:
        n = BM_LADDER.index(b)
        return f"{n} {'год' if n == 1 else 'года' if n < 5 else 'лет'} без аварий"
    return "похоже на недавнюю аварию"


def risk_band(rel: float) -> str:
    """Уровень риска по отношению к средней частоте портфеля."""
    return "низкий" if rel < 0.9 else "средний" if rel < 1.5 else "повышенный" if rel < 3 else "высокий"


class Scorer:
    """Четыре модели одного полиса: тарифная формула (numpy), MLP (ONNX), CatBoost (numpy) и итоговая CANN (ONNX)."""

    def __init__(self, models_dir: str | Path = "models"):
        self.models_dir = Path(models_dir)
        self.cann = FrequencyModel(self.models_dir)
        self.mlp = FrequencyModel(self.models_dir, "mlp.onnx") if (self.models_dir / "mlp.onnx").exists() else None
        cb = self.models_dir / "catboost_lite.json.gz"
        self.catboost = CatBoostLite.load(cb) if cb.exists() else None
        self.encoder = self.cann.encoder
        card, sev = _card(self.cann)
        self.quantiles = np.asarray(card["risk_score_quantiles"])
        self.severity = sev
        path = self.models_dir / "web_meta.json"
        self.web_meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"test_metrics": {}, "segments": []}
        self.segments = {(r["age"], r["bm"]): r for r in self.web_meta["segments"]}

    @property
    def available(self) -> list[str]:
        return [k for k in MODELS if k not in ("mlp", "catboost") or getattr(self, k) is not None]

    def frequency(self, key: str, policies: list[Mapping[str, Any]]) -> dict[str, np.ndarray]:
        """Частота по выбранной модели; для CANN дополнительно формула и поправка, для ансамблей — сети."""
        if key == "glm":
            x = self.encoder.encode(policies)["x_glm"]
            f = np.exp(x @ self.cann.glm_params)
            return {"freq": f, "members": None}
        if key == "catboost" and self.catboost is not None:
            return {"freq": self.catboost.predict(self.encoder.base(policies)), "members": None}
        fm = {"cann": self.cann, "mlp": self.mlp}.get(key)
        if fm is None:
            raise KeyError(key)
        r = fm.predict(policies)
        out = {"freq": r["freq"], "members": r["member_freq"]}
        if key == "cann":
            out.update(glm=r["glm_freq"], correction=r["correction"])
        return out

    def percentile(self, freq: float) -> int:
        """Доля полисов портфеля (validation, 101 730), у которых прогноз ниже, — в процентах."""
        return int(np.clip(np.searchsorted(self.quantiles, freq) - 1, 0, 100))

    def explain(self, policy: Mapping[str, Any], key: str = "cann") -> dict[str, Any]:
        """Прогноз полиса и разбор «почему»: для каждого признака — во сколько раз прогноз изменился бы,
        если бы этот признак был как у типичного полиса (остальные без изменений).

        Для тарифной формулы такие множители перемножаются точно; у нейросетей признаки взаимодействуют,
        поэтому произведение множителей приблизительно равно отношению к типичному полису."""
        t0 = time.perf_counter()
        variants = [dict(policy)]
        for cols in EFFECT_GROUPS.values():
            variants.append({**policy, **{c: REFERENCE_POLICY[c] for c in cols}})
        variants.append(dict(REFERENCE_POLICY))
        r = self.frequency(key, variants)
        f = r["freq"]
        lam, ref = float(f[0]), float(f[-1])
        effects = []
        for i, (g, cols) in enumerate(EFFECT_GROUPS.items(), start=1):
            ratio = lam / float(f[i])
            same = all(str(policy[c]) == str(REFERENCE_POLICY[c]) for c in cols)
            effects.append({"feature": g, "ratio": ratio, "same_as_typical": same})
        effects.sort(key=lambda e: abs(np.log(e["ratio"])), reverse=True)
        ms = (time.perf_counter() - t0) * 1000

        claim = self.severity.get("credibility", {}).get("by_age", {}).get(age_group(float(policy["DrivAge"])),
                                                                         self.severity["mean_claim"])
        p0, p1 = float(np.exp(-lam)), float(lam * np.exp(-lam))
        rel = lam / PORTFOLIO_FREQ
        out: dict[str, Any] = {
            "model": key, "freq": lam, "typical_freq": ref, "vs_typical": lam / ref, "vs_portfolio": rel,
            "risk_score": self.percentile(lam), "risk_level": risk_band(rel),
            "p_claims": {"0": p0, "1": p1, "2+": max(0.0, 1 - p0 - p1)},
            "mean_claim": claim, "premium": lam * claim, "effects": effects, "inference_ms": ms,
        }
        if r["members"] is not None:
            m = r["members"][0].astype(float)
            out.update(members=m.tolist(), premium_low=float(m.min()) * claim, premium_high=float(m.max()) * claim)
        if key == "cann":
            corr = r["correction"]
            out.update(formula_freq=float(r["glm"][0]), correction=float(corr[0]))
            drivers = [{"feature": g, "ratio": float(corr[0] / corr[i])} for i, g in enumerate(EFFECT_GROUPS, start=1)]
            out["correction_drivers"] = sorted(drivers, key=lambda d: abs(np.log(d["ratio"])), reverse=True)
        seg = self.segments.get((age_group(float(policy["DrivAge"])), bm_group(float(policy["BonusMalus"]))))
        if seg:
            e = seg["exposure"]
            out["support"] = {**seg, "level": "высокая" if e >= 500 else "средняя" if e >= 100 else "низкая"}
        out["others"] = {k: float(self.frequency(k, [policy])["freq"][0]) for k in self.available if k != key}
        return out


def main() -> None:
    import argparse

    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows: вывод в файл иначе идёт в cp1251
    ap = argparse.ArgumentParser(description="Прогноз частоты убытков ОСАГО через ONNX Runtime")
    ap.add_argument("--models", default="models")
    ap.add_argument("--age", type=float, help="возраст водителя (без параметров — три примера полисов)")
    ap.add_argument("--bm", type=float, default=100, help="бонус-малус, 50–230")
    ap.add_argument("--power", type=float, default=6)
    ap.add_argument("--veh-age", type=float, default=5)
    ap.add_argument("--density", type=float, default=1000)
    ap.add_argument("--area", default="C")
    ap.add_argument("--brand", default="B1")
    ap.add_argument("--gas", default="Regular", choices=["Regular", "Diesel"])
    ap.add_argument("--region", default="R24")
    a = ap.parse_args()

    if a.age is None:
        policies = DEMO_POLICIES
    else:
        policies = [{"VehPower": a.power, "VehAge": a.veh_age, "DrivAge": a.age, "BonusMalus": a.bm,
                     "Density": a.density, "Area": a.area, "VehBrand": a.brand, "VehGas": a.gas, "Region": a.region}]
    fm = FrequencyModel(a.models)
    for p in policies:
        errors = validate_policy(p, fm.encoder.cat_vocab)
        if errors:
            raise SystemExit("Ошибка во входе: " + "; ".join(errors))
    t0 = time.perf_counter()
    res = explain(fm, policies)
    ms = (time.perf_counter() - t0) * 1000

    for p, r in zip(policies, res):
        print(f"\nВодитель {p['DrivAge']:.0f} лет, BM {p['BonusMalus']:.0f}, мощность {p['VehPower']:.0f}, "
              f"машине {p['VehAge']:.0f} лет, {p['VehGas']}, {p['VehBrand']}, регион {p['Region']}")
        print(f"  Тарифная формула:       {r['glm_freq']:.3f} аварии в год")
        print(f"  Поправка нейросети:     ×{r['correction']:.2f}")
        print(f"  Итог CANN:              {r['freq']:.3f} аварии в год (примерно одна авария за {1 / r['freq']:.0f} лет)")
        print(f"  Три сети ансамбля:      " + " / ".join(f"{v:.3f}" for v in r["members"]))
        print(f"  Риск-скор:              {r['risk_score']} из 100 (рискованнее {r['risk_score']} % полисов)")
        print(f"  Чистая премия:          {r['premium']:.0f} € в год (средний убыток {r['mean_claim']:.0f} €)")
    print(f"\nВремя расчёта: {ms:.1f} мс на {len(policies)} полис(а), ONNX Runtime, CPU")


if __name__ == "__main__":
    main()
