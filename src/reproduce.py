"""Полное воспроизведение работы одной командой: данные → baseline → обучение → test → ONNX → сверка чисел.

    python -m src.reproduce            # итоговая модель (3 сети), формула и CatBoost
    python -m src.reproduce --full     # то же, но все 18 конфигураций × 3 seed
    python -m src.reproduce --check    # ничего не обучать, только сверить текущие результаты с эталоном

Эталон — reports/reference_metrics.json (числа из отчёта). Скрипт перезаписывает файлы в models/ и reports/;
вернуть исходные: git restore models reports.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config

REFERENCE = ROOT / "reports" / "reference_metrics.json"
# На той же машине числа совпадают полностью. На другой видеокарте или процессоре возможны малые отличия:
# допуск по девиации меньше, чем разница между моделью и формулой (0,0049).
TOLERANCE = {"poisson_deviance": 0.0005, "d2": 0.002, "gini": 0.005}


def steps(full: bool) -> list[list[str]]:
    final = load_config("configs/train.yaml")["final_experiment"]
    train = ["src.train", "--config", "configs/train.yaml"] + ([] if full else ["--only", final])
    return [["src.data", "--config", "configs/data.yaml"], ["src.baseline", "--config", "configs/baseline.yaml"], train,
            ["src.evaluate", "--config", "configs/evaluate.yaml"], ["src.export_onnx", "--config", "configs/export.yaml"]]


def current_metrics(reports: Path = ROOT / "reports") -> dict[str, dict[str, float]]:
    """Метрики формулы, CatBoost и итоговой модели на test; отдельные сети — на validation."""
    test = pd.read_csv(reports / "test_metrics.csv").set_index("model")
    out = {f"test: {name}": {k: float(test.loc[name, k]) for k in TOLERANCE}
           for name in ("E1_glm_poisson", "CB_catboost", "CANN_final")}
    final = load_config("configs/train.yaml")["final_experiment"]
    runs = pd.read_csv(reports / "experiments_runs.csv")
    for _, r in runs[runs["experiment"] == final].sort_values("seed").iterrows():
        out[f"validation: {final}, seed {int(r['seed'])}"] = {k: float(r[k]) for k in TOLERANCE}
    return out


def compare(reference: dict[str, dict[str, float]], current: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows = []
    for name, metrics in reference.items():
        for key, ref in metrics.items():
            now = current.get(name, {}).get(key, float("nan"))
            diff = abs(now - ref)
            status = "совпало" if diff < 1e-9 else "в допуске" if diff <= TOLERANCE[key] else "НЕ СОВПАЛО"
            rows.append({"что": name, "метрика": key, "эталон": ref, "сейчас": now, "разница": diff, "итог": status})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Воспроизведение результатов работы")
    ap.add_argument("--full", action="store_true", help="обучить все 18 конфигураций, а не только итоговую")
    ap.add_argument("--check", action="store_true", help="только сверить числа, без обучения")
    a = ap.parse_args()
    if not a.check:
        plan = steps(a.full)
        for i, cmd in enumerate(plan, 1):
            print(f"\n=== Шаг {i} из {len(plan)}: python -m {' '.join(cmd)}", flush=True)
            subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, check=True)
    table = compare(json.loads(REFERENCE.read_text(encoding="utf-8")), current_metrics())
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    ok = not (table["итог"] == "НЕ СОВПАЛО").any()
    print("\nВсе числа совпадают с эталоном." if ok else "\nЕсть расхождения больше допуска.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
