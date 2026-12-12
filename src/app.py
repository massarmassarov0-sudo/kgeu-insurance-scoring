"""Базовое решение задачи в терминале: реальные полисы тестовой выборки → прогноз модели → сравнение с фактом.

    python -m src.app                          # 5 полисов-примеров и сравнение по группам
    python -m src.app --seed 7                 # другие полисы-примеры
    python -m src.app --policies 0             # только группы
    python -m src.app --age 18 25 --bm 90 150  # своя группа: возраст 18–25, бонус-малус 90–150
    python -m src.app --id 4145001             # конкретный полис по номеру
    python -m src.app --save reports/app_demo.txt   # то же + сохранить вывод в файл (UTF-8)

Полисы берутся из test: модель их не видела ни при обучении, ни при выборе. Прогноз считает
ONNX-модель (src/inference.py), как в будущем веб-приложении. Для объяснения рядом показан прогноз
одной тарифной формулы и поправка нейросети к ней.

Почему есть группы: авария одного водителя — во многом случайность, и даже точная модель для
одного полиса «ошибается». Точность видна на группе: сколько аварий модель ждала и сколько было.
"""

from __future__ import annotations

import argparse
import json
import sys
import math
import time

import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.data import FEATURES
from src.inference import FrequencyModel, age_group

GAS_RU = {"Regular": "бензин", "Diesel": "дизель"}


# --------------------------------------------------------------------------- расчёты

def p_at_least(k: int, mu: float) -> float:
    """Вероятность не меньше k аварий при пуассоновском среднем mu."""
    return 1.0 - sum(math.exp(-mu) * mu ** j / math.factorial(j) for j in range(k))


def predict_frame(fm: FrequencyModel, df: pd.DataFrame, batch: int = 20000) -> pd.DataFrame:
    """Прогнозы модели и формулы для таблицы полисов (батчами)."""
    parts = []
    for s in range(0, len(df), batch):
        chunk = df.iloc[s:s + batch]
        r = fm.predict(chunk[FEATURES].to_dict("records"))
        parts.append(pd.DataFrame({
            "freq": r["freq"], "glm_freq": r["glm_freq"], "correction": r["correction"],
            "m1": r["member_freq"][:, 0], "m2": r["member_freq"][:, 1], "m3": r["member_freq"][:, 2],
        }, index=chunk.index))
    out = df.join(pd.concat(parts))
    out["exp_cann"] = out["freq"] * out["Exposure"]
    out["exp_glm"] = out["glm_freq"] * out["Exposure"]
    return out


def verdict(claims: int, mu: float) -> str:
    """Вывод по одному полису обычными словами."""
    p0 = math.exp(-mu)
    if claims == 0:
        if p0 >= 0.9:
            return f"Аварий нет, как и ожидалось: модель давала {p0:.0%} шансов пройти срок без аварий."
        return (f"Риск был повышенный, но аварии не случилось. Это нормально: даже для такого полиса "
                f"шанс пройти срок без аварий — {p0:.0%}.")
    p = p_at_least(claims, mu)
    if p < 0.05:
        return (f"Редкое событие: модель давала всего {p:.1%} на {claims} {claims_word(claims)} и больше. "
                f"Одиночные аварии во многом случайны — поэтому точность смотрят по группам (ниже).")
    return f"Авария случилась; модель оценивала риск как заметный: {p:.0%} на такой исход."


def pick_examples(df: pd.DataFrame, n: int, seed: int) -> list[tuple[str, int]]:
    """Полисы-примеры разных типов (с экспозицией от полугода, чтобы было что сравнивать)."""
    rng = np.random.default_rng(seed)
    d = df[df["Exposure"] >= 0.5]
    hi, lo = d["freq"].quantile(0.9), d["freq"].quantile(0.2)
    kinds = [
        ("Рискованный полис, авария была", d[(d["freq"] >= hi) & (d["ClaimNb"] > 0)]),
        ("Спокойный полис, аварий нет", d[(d["freq"] <= lo) & (d["ClaimNb"] == 0)]),
        ("Нейросеть сильно подняла прогноз формулы", d[(d["correction"] >= 1.5) & (d["ClaimNb"] > 0)]),
        ("Нейросеть сильно снизила прогноз формулы", d[(d["correction"] <= 0.7) & (d["ClaimNb"] == 0)]),
        ("Авария, которую модель не ждала", d[(d["freq"] <= lo) & (d["ClaimNb"] > 0)]),
        ("Рискованный полис без аварии", d[(d["freq"] >= hi) & (d["ClaimNb"] == 0)]),
    ]
    out = []
    for title, part in kinds[:n]:
        if len(part):
            out.append((title, int(rng.choice(part.index))))
    return out


# --------------------------------------------------------------------------- вывод

def num(x: float, nd: int = 0) -> str:
    """Число с пробелом между тысячами: 101 384."""
    return f"{x:,.{nd}f}".replace(",", " ")


def years(n: float) -> str:
    n = int(round(n))
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} год"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} года"
    return f"{n} лет"


def claims_word(k: int) -> str:
    return "аварию" if k == 1 else "аварии" if k in (2, 3, 4) else "аварий"


def bm_text(bm: float) -> str:
    if bm <= 50:
        return "лучший, давно без аварий"
    if bm < 100:
        return "есть скидка за безаварийность"
    if bm == 100:
        return "стартовый"
    return "надбавка за прошлые аварии"


def print_policy(title: str, r: pd.Series, mean_claim: dict[str, float], quantiles: np.ndarray) -> None:
    claim = mean_claim.get(age_group(r["DrivAge"]), mean_claim["_all"])
    score = int(np.clip(np.searchsorted(quantiles, r["freq"]) - 1, 0, 100))
    print(f"\n━━ {title} ━━  полис № {int(r['IDpol'])}")
    print(f"  Водитель:   {years(r['DrivAge'])}, бонус-малус {r['BonusMalus']:.0f} ({bm_text(r['BonusMalus'])})")
    print(f"  Машина:     мощность {r['VehPower']:.0f}, возраст {years(r['VehAge'])}, "
          f"{GAS_RU.get(r['VehGas'], r['VehGas'])}, марка {r['VehBrand']}")
    print(f"  Место:      регион {r['Region']}, зона {r['Area']}, плотность {num(r['Density'])} чел./км²")
    print(f"  Срок:       {r['Exposure']:.2f} года наблюдения")
    print("  Прогноз:")
    print(f"    тарифная формула       {r['glm_freq']:.3f} аварии в год")
    print(f"    поправка нейросети     ×{r['correction']:.2f}")
    print(f"    итог модели (CANN)     {r['freq']:.3f} аварии в год → за срок {r['exp_cann']:.3f}")
    print(f"    три сети ансамбля      {r['m1']:.3f} / {r['m2']:.3f} / {r['m3']:.3f}")
    print(f"    риск-скор              {score} из 100;  чистая премия ≈ {r['freq'] * claim:.0f} € в год")
    amount = f", выплаты {num(r['ClaimAmount'])} €" if r["ClaimNb"] > 0 else ""
    print(f"  На самом деле: аварий {int(r['ClaimNb'])}{amount}")
    print(f"  Вывод: {verdict(int(r['ClaimNb']), r['exp_cann'])}")


def error_text(expected: float, actual: float) -> str:
    if actual == 0:
        return "—"
    diff = (expected - actual) / actual
    if abs(diff) < 0.05:
        return "почти точно"
    return f"{'завысила' if diff > 0 else 'занизила'} на {abs(diff):.0%}"


def print_group(title: str, g: pd.DataFrame) -> None:
    actual = int(g["ClaimNb"].sum())
    e_glm, e_cann = g["exp_glm"].sum(), g["exp_cann"].sum()
    print(f"\n▶ {title}")
    print(f"  полисов {num(len(g))}, лет наблюдения {num(g['Exposure'].sum())}")
    if len(g) == 0:
        return
    print(f"  На самом деле аварий:           {actual:>7}")
    print(f"  Ожидала тарифная формула:       {e_glm:>7.0f}   ({error_text(e_glm, actual)})")
    print(f"  Ожидала итоговая модель CANN:   {e_cann:>7.0f}   ({error_text(e_cann, actual)})")
    if actual >= 30:
        closer = "CANN" if abs(e_cann - actual) < abs(e_glm - actual) else "формула"
        print(f"  → ближе к реальности: {closer}")
    else:
        print("  → аварий мало (< 30), разница может быть случайной")


def band(series: pd.Series, lo: float, hi: float) -> pd.Series:
    return (series >= lo) & (series <= hi)


# --------------------------------------------------------------------------- запуск

class Tee:
    """Печать одновременно в терминал и в файл."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> None:
        for st in self.streams:
            st.write(text)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows: вывод в файл иначе идёт в cp1251
    ap = argparse.ArgumentParser(description="Прогноз частоты аварий для реальных полисов тестовой выборки")
    ap.add_argument("--models", default="models")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--policies", type=int, default=5, help="сколько полисов-примеров показать (0–6)")
    ap.add_argument("--seed", type=int, default=42, help="другой seed — другие полисы-примеры")
    ap.add_argument("--id", type=int, help="показать конкретный полис тестовой выборки по номеру IDpol")
    ap.add_argument("--age", type=float, nargs=2, metavar=("ОТ", "ДО"), help="своя группа: возраст водителя")
    ap.add_argument("--bm", type=float, nargs=2, metavar=("ОТ", "ДО"), help="своя группа: бонус-малус")
    ap.add_argument("--region", help="своя группа: регион, например R82")
    ap.add_argument("--save", help="сохранить вывод ещё и в файл (UTF-8), например reports/app_demo.txt")
    a = ap.parse_args()
    if a.save:
        sys.stdout = Tee(sys.stdout, open(a.save, "w", encoding="utf-8"))

    t0 = time.perf_counter()
    cfg = load_config(a.data_config)
    df = pd.read_parquet(resolve(cfg["processed_dir"]) / "freMTPL2.parquet")
    test = df[df["split"] == "test"].copy()
    fm = FrequencyModel(a.models)
    test = predict_frame(fm, test)
    card = json.loads((fm.models_dir / "model_card.json").read_text(encoding="utf-8"))
    sev = json.loads((fm.models_dir / "severity.json").read_text(encoding="utf-8"))
    mean_claim = {**sev.get("credibility", {}).get("by_age", {}), "_all": sev["mean_claim"]}
    quantiles = np.asarray(card["risk_score_quantiles"])
    secs = time.perf_counter() - t0

    print("Модель: тарифная формула + нейросетевая поправка (CANN), среднее трёх сетей, ONNX Runtime.")
    print(f"Тестовая выборка: {num(len(test))} полисов — модель их не видела. Прогноз для всех за {secs:.1f} с.")

    if a.id is not None:
        if a.id not in set(test["IDpol"]):
            raise SystemExit(f"Полиса {a.id} нет в тестовой выборке")
        print_policy("Выбранный полис", test.loc[test["IDpol"] == a.id].iloc[0], mean_claim, quantiles)
        return

    if a.age or a.bm or a.region:
        mask = pd.Series(True, index=test.index)
        parts = []
        if a.age:
            mask &= band(test["DrivAge"], *a.age)
            parts.append(f"возраст {a.age[0]:.0f}–{a.age[1]:.0f}")
        if a.bm:
            mask &= band(test["BonusMalus"], *a.bm)
            parts.append(f"бонус-малус {a.bm[0]:.0f}–{a.bm[1]:.0f}")
        if a.region:
            mask &= test["Region"] == a.region
            parts.append(f"регион {a.region}")
        print_group("Своя группа: " + ", ".join(parts), test[mask])
        return

    if a.policies > 0:
        print("\n═══ ЧАСТЬ 1. Отдельные полисы ═══")
        for title, idx in pick_examples(test, a.policies, a.seed):
            print_policy(title, test.loc[idx], mean_claim, quantiles)

    print("\n═══ ЧАСТЬ 2. Группы полисов: сколько аварий ждали и сколько было ═══")
    print_group("Все полисы тестовой выборки", test)
    print_group("Молодые водители 18–20 лет", test[band(test["DrivAge"], 18, 20)])
    print_group("Водители 51–70 лет с бонус-малусом 51–70", test[band(test["DrivAge"], 51, 70) & band(test["BonusMalus"], 51, 70)])
    print_group("Водители 71+ с бонус-малусом 51–70", test[(test["DrivAge"] >= 71) & band(test["BonusMalus"], 51, 70)])
    print_group("Где нейросеть подняла прогноз формулы в 1,5–2,5 раза", test[band(test["correction"], 1.5, 2.5)])
    print_group("Где нейросеть снизила прогноз формулы (меньше ×0,7)", test[test["correction"] < 0.7])


if __name__ == "__main__":
    main()
