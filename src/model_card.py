"""Model card в Markdown: models/model_card.json (+ reports/test_*.csv) → models/model_card.md.

    python -m src.model_card            # вызывается и в конце src/export_onnx.py

Только стандартная библиотека: таблицы сравнения и справедливости читаются из CSV, если они есть.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


def _f(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def render(card: dict, reports_dir: Path) -> str:
    m, eq, q = card["metrics"], card["equivalence"], card["quantization"]
    L = [f"# Model card: {card['name']}", "",
         f"Версия {card['version']} · дата сборки {card['created']} · автор: Массаров Айнур (ПМ-2-23, КГЭУ)", "",
         "## Назначение", "", f"- **Задача:** {card['task']}.", f"- **Применение:** {card['intended_use']}.",
         "- **Не предназначена** для решения об отказе в страховании конкретному лицу без участия андеррайтера.", "",
         "## Данные", "", f"- {card['data']}; разбиение 70/15/15 по группам одинаковых полисов (утечка исключена).",
         "- Лицензия CC0. Персональных данных нет: полисы обезличены, пол и другие запрещённые признаки отсутствуют.", "",
         "## Модель", "", f"- **Архитектура:** {card['architecture']}.",
         f"- **Обучаемых параметров:** {card['n_parameters']:,}".replace(",", " ") + ".",
         "- **Функция потерь:** пуассоновская с offset = log(экспозиции); AdamW, early stopping по validation.",
         f"- **Предобработка:** {card['preprocessing']}.", f"- **Постобработка:** {card['postprocessing']}.", "",
         "## Входы и выходы ONNX", "", "| Имя | Тип | Форма | Описание |", "|---|---|---|---|"]
    for io in card["onnx"]["inputs"] + card["onnx"]["outputs"]:
        L.append(f"| `{io['name']}` | {io['dtype']} | [{', '.join(map(str, io['shape']))}] | {io['description']} |")
    L += ["", f"Файл `{card['onnx']['file']}`, opset {card['onnx']['opset']}, экспортёр {card['onnx']['exporter']}, "
          f"динамическая ось batch. Размер: ONNX {_f(card['sizes_kb']['model_onnx_kb'], 0)} КБ, "
          f"PyTorch {_f(card['sizes_kb']['model_pt_kb'], 0)} КБ.", "",
          "## Качество", "", "| Выборка | Девиация Пуассона | D² | Gini | A/E |", "|---|---|---|---|---|"]
    for name, key in (("validation", "validation"), ("test (101 384 полиса)", "test")):
        r = m[key]
        L.append(f"| {name} | {_f(r['poisson_deviance'], 5)} | {_f(r['d2'] * 100, 2)} % | {_f(r['gini'], 3)} | "
                 f"{_f(r['ae_ratio'], 3)} |")
    rows = [r for r in _csv(reports_dir / "test_metrics.csv") if "seed" not in r["model"]]
    if rows:
        L += ["", "Сравнение на test:", "", "| Модель | Девиация | D² | Gini |", "|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['label']} | {_f(float(r['poisson_deviance']), 5)} | {_f(float(r['d2']) * 100, 2)} % | "
                     f"{_f(float(r['gini']), 3)} |")
    boot = {r["model"]: r for r in _csv(reports_dir / "test_bootstrap.csv") if r["metric"] == "poisson_deviance"}
    if "CB_catboost" in boot:
        b = boot["CB_catboost"]
        L += ["", f"Bootstrap (1000 повторов по группам полисов): разница девиации CatBoost − CANN "
              f"{_f(float(b['diff_vs_final']), 5)} [{_f(float(b['diff_ci_low']), 5)}; {_f(float(b['diff_ci_high']), 5)}], "
              f"CANN лучше в {_f(float(b['share_final_better']) * 100, 1)} % выборок — уровень CatBoost, разница в пределах "
              "статистической погрешности."]
    fair = [r for r in _csv(reports_dir / "test_fairness.csv") if r["model"] == "CANN_final"]
    if fair:
        names = {"DrivAgeG": "возраст водителя", "Region": "регион", "Area": "зона", "VehGas": "топливо"}
        L += ["", "## Справедливость", "",
              "Проверка A/E (факт / прогноз) по группам с точными пуассоновскими 95 % интервалами на test:", "",
              "| Признак | Групп | Значимых отклонений | Макс. отклонение A/E от 1 |", "|---|---|---|---|"]
        for r in fair:
            L.append(f"| {names.get(r['variable'], r['variable'])} | {r['n_groups']} | {r['groups_significant']} | "
                     f"{_f(float(r['max_abs_ae_dev']), 3)} |")
        L += ["", "Возраст используется как тарифный фактор (в автостраховании ЕС разрешён; пол запрещён с 2012 г. — "
              "решение Суда ЕС по делу Test-Achats) — пола в данных нет. "
              "Без возраста точность падает, а возраст частично «просачивается» через бонус-малус (прокси-эффект)."]
    L += ["", "## ONNX: эквивалентность и скорость", "",
          f"- Максимальное расхождение с PyTorch на всей validation: {eq['max_log_freq_diff']:.1e} по log-частоте, "
          f"{eq['max_freq_diff']:.1e} по частоте (допуск {eq['tolerance']:g}) — "
          f"{'пройдено' if eq['passed'] else 'НЕ пройдено'}; предобработка numpy = pandas (расхождение "
          f"{eq['x_num_max_abs_diff']:g}).", "",
          "| Движок | Устройство | Batch | Что | p50, мс | p95, мс | p99, мс |", "|---|---|---|---|---|---|---|"]
    for r in card["latency_ms"]:
        L.append(f"| {r['engine']} | {r['device']} | {r['batch_size']} | {r['what']} | {_f(r['p50_ms'], 3)} | "
                 f"{_f(r['p95_ms'], 3)} | {_f(r['p99_ms'], 3)} |")
    L += ["", "Замеры: один поток CPU, прогрев 20 запусков, 1000/500/100 повторов для batch 1/32/1024.", "",
          f"- **Квантование INT8:** {'применено' if q['applied_to_final_model'] else 'не применяется'} — файл "
          f"{_f(q['size_kb'], 0)} КБ, отклонение прогноза до {_f(q['freq_max_rel_diff_vs_fp32'] * 100, 0)} %, "
          f"A/E {_f(q['val_metrics']['ae_ratio'], 3)}.", "",
          "## Ограничения", ""]
    L += [f"- {x}" for x in card["limitations"]]
    env = card["env"]
    L += ["", "## Окружение", "", ", ".join(f"{k} {v}" for k, v in env.items()), ""]
    return "\n".join(L)


def write(models_dir: str | Path = "models", reports_dir: str | Path = "reports") -> Path:
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    card = json.loads((models_dir / "model_card.json").read_text(encoding="utf-8"))
    out = models_dir / "model_card.md"
    out.write_text(render(card, reports_dir), encoding="utf-8")
    return out


if __name__ == "__main__":
    print("written", write())
