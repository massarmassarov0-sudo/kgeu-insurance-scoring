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


def _hours(path: Path) -> float:
    """Суммарное время обучения из протокола экспериментов, часов."""
    return sum(float(r["fit_seconds"]) for r in _csv(path)) / 3600


def _rub(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " руб."


def render(card: dict, reports_dir: Path) -> str:
    """Разделы идут в порядке шаблона model card из методических указаний."""
    m, eq, q, env = card["metrics"], card["equivalence"], card["quantization"], card["env"]
    L = [f"# Model card: {card['name']}", "", "## Общие сведения", "",
         "- **Автор, группа:** Массаров Айнур, ПМ-2-23, КГЭУ.", f"- **Дата, версия:** {card['created']}, {card['version']}.",
         f"- **Тип задачи:** {card['task']}.",
         "- **Лицензия модели:** отдельная лицензия не назначена, учебная работа.", "",
         "## Назначение", "", f"- **Что делает:** {card['intended_use']}.",
         "- **Пользователи:** сотрудники страховой компании.",
         "- **Границы применимости:** один страховщик, Франция; для другого рынка модель нужно обучить заново.",
         "- **Не должна** отказывать в страховании конкретному человеку без участия специалиста.", "",
         "## Данные", "", f"- **Источник:** {card['data']}, версия 1, лицензия CC0.",
         "- **Объём:** train 474 899, validation 101 730, test 101 384 полиса (70/15/15). Одинаковые полисы всегда "
         "попадают в одну выборку, чтобы не было утечки.",
         f"- **Предобработка:** {card['preprocessing']}.",
         "- **Известные смещения:** мало полисов у водителей старше 70 лет с бонус-малусом от 100.", "",
         "## Архитектура и обучение", "", f"- **Архитектура:** {card['architecture']}.",
         f"- **Обучаемых параметров:** {card['n_parameters']:,}".replace(",", " ") + ".",
         "- **Функция потерь, оптимизатор:** пуассоновская с offset = log(экспозиции); AdamW, ранняя остановка по validation.",
         "- **Гиперпараметры:** lr 0,002, batch 2048, dropout 0,44, weight decay 0,0005, до 60 эпох, patience 8 "
         "(`configs/train.yaml`, `E5_cann_ple`).",
         f"- **GPU-часы:** {_f(_hours(reports_dir / 'experiments_runs.csv'), 2)} на все конфигурации × 3 seed и 1,33 на подбор "
         "параметров (GTX 1650).",
         "- **Seed:** 42, 43, 44.", "- **Окружение:** " + ", ".join(f"{k} {v}" for k, v in env.items()) + ".",
         f"- **Постобработка:** {card['postprocessing']}.", "",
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
              f"CANN лучше в {_f(float(b['share_final_better']) * 100, 1)} % выборок: модели на одном уровне, разница "
              "в пределах статистической погрешности."]
    fair = [r for r in _csv(reports_dir / "test_fairness.csv") if r["model"] == "CANN_final"]
    if fair:
        names = {"DrivAgeG": "возраст водителя", "Region": "регион", "Area": "зона", "VehGas": "топливо"}
        L += ["", "**По подгруппам** (test): A/E — отношение факта к прогнозу, 95 % интервалы Пуассона.", "",
              "| Признак | Групп | Значимых отклонений | Макс. отклонение A/E от 1 |", "|---|---|---|---|"]
        for r in fair:
            L.append(f"| {names.get(r['variable'], r['variable'])} | {r['n_groups']} | {r['groups_significant']} | "
                     f"{_f(float(r['max_abs_ae_dev']), 3)} |")
    L += ["", "**Анализ ошибок:** `reports/test_errors.csv` и `notebooks/04_evaluation.ipynb`.", "",
          "## ONNX", "", "| Имя | Тип | Форма | Описание |", "|---|---|---|---|"]
    for io in card["onnx"]["inputs"] + card["onnx"]["outputs"]:
        L.append(f"| `{io['name']}` | {io['dtype']} | [{', '.join(map(str, io['shape']))}] | {io['description']} |")
    L += ["", f"- **Файл:** `{card['onnx']['file']}`, opset {card['onnx']['opset']}, динамическая ось batch; "
          f"{_f(card['sizes_kb']['model_onnx_kb'], 0)} КБ (PyTorch — {_f(card['sizes_kb']['model_pt_kb'], 0)} КБ).",
          f"- **Расхождение с PyTorch** на всей validation: {eq['max_log_freq_diff']:.1e} по log-частоте, "
          f"{eq['max_freq_diff']:.1e} по частоте (допуск {eq['tolerance']:g}) — "
          f"{'пройдено' if eq['passed'] else 'НЕ пройдено'}.",
          f"- **Квантование INT8:** {'применено' if q['applied_to_final_model'] else 'не применяется'} — файл "
          f"{_f(q['size_kb'], 0)} КБ, но прогноз отклоняется до {_f(q['freq_max_rel_diff_vs_fp32'] * 100, 0)} %, "
          f"A/E {_f(q['val_metrics']['ae_ratio'], 3)}.", "",
          "| Движок | Устройство | Batch | Что | p50, мс | p95, мс | p99, мс |", "|---|---|---|---|---|---|---|"]
    for r in card["latency_ms"]:
        L.append(f"| {r['engine']} | {r['device']} | {r['batch_size']} | {r['what']} | {_f(r['p50_ms'], 3)} | "
                 f"{_f(r['p95_ms'], 3)} | {_f(r['p99_ms'], 3)} |")
    L += ["", "Замеры: один поток CPU, прогрев 20 запусков, 1000/500/100 повторов для batch 1/32/1024.", "",
          "## Ограничения и риски", ""]
    L += [f"- {x}" for x in card["limitations"]]
    L += ["- **Риски ошибок:** завышение отдельных поправок сети, редкие сочетания признаков",
          "- **Этика и право:** персональных данных нет, полисы обезличены; возраст — чувствительный признак, "
          "а без него он частично «просачивается» через бонус-малус",
          "- **Мониторинг:** следить за отношением факта к прогнозу и составом портфеля, переобучать раз в квартал"]
    eco = {r["key"]: float(r["value"]) for r in _csv(reports_dir / "economics_summary.csv")
           if r["key"] in ("CAPEX_local", "OPEX_local", "TCO_local", "Cinf_local")}
    if len(eco) == 4:
        L += ["", "## Экономика (собственный сервер)", "", f"- **CAPEX:** {_rub(eco['CAPEX_local'])}",
              f"- **OPEX за год:** {_rub(eco['OPEX_local'])}", f"- **TCO за 3 года:** {_rub(eco['TCO_local'])}",
              f"- **Себестоимость расчёта:** {_f(eco['Cinf_local'], 2)} руб.",
              "", "Расчёт и источники цен: `reports/economics.xlsx`, `configs/economics.yaml`."]
    return "\n".join([*L, ""])


WEB_MODELS = {"glm": "E1_glm_poisson", "mlp": "E2_mlp_ensemble", "catboost": "CB_catboost", "cann": "CANN_final"}


def web_meta(reports_dir: Path) -> dict:
    """Справка для web-приложения (models/web_meta.json, попадает в Docker-образ вместе с моделями):
    метрики четырёх моделей на test и объём данных по клеткам «возраст × бонус-малус» — по нему
    приложение предупреждает, что похожих полисов мало и прогноз ненадёжен."""
    metrics = {r["model"]: r for r in _csv(reports_dir / "test_metrics.csv")}
    out: dict = {"source": "reports/test_metrics.csv, reports/test_segments_age_bm.csv (test, 101 384 полиса)",
                 "test_metrics": {}, "segments": []}
    for key, name in WEB_MODELS.items():
        if name in metrics:
            r = metrics[name]
            out["test_metrics"][key] = {"deviance": float(r["poisson_deviance"]), "d2": float(r["d2"]),
                                        "gini": float(r["gini"]), "n_params": int(float(r["n_params"] or 0))}
    for r in _csv(reports_dir / "test_segments_age_bm.csv"):
        out["segments"].append({"age": r["age"], "bm": r["bm"], "exposure": round(float(r["e"]), 1),
                                "claims": int(float(r["y"])), "ae_cann": round(float(r["ae_CANN_final"]), 3),
                                "mu_glm": round(float(r["mu_E1_glm_poisson"]), 1),
                                "mu_catboost": round(float(r["mu_CB_catboost"]), 1),
                                "mu_cann": round(float(r["mu_CANN_final"]), 1)})
    boot = [r for r in _csv(reports_dir / "test_bootstrap.csv")
            if r["model"] == "E1_glm_poisson" and r["metric"] == "poisson_deviance"]
    if boot:
        b = boot[0]
        out["bootstrap_vs_glm"] = {"diff": float(b["diff_vs_final"]), "ci_low": float(b["diff_ci_low"]),
                                   "ci_high": float(b["diff_ci_high"]), "share_cann_better": float(b["share_final_better"])}
    out["groups"] = CORRECTION_GROUPS
    return out


# Группы полисов test, где сеть спорит с формулой: факт и ожидания обеих моделей (число аварий).
# Источник: reports/app_demo.txt (python -m src.app) и раздел «кто прав» ноутбука 04 (группа > ×2,5:
# 793 полиса, 142 аварии, A/E формулы 3,46, CANN 0,98 → ожидания 142/3,46 и 142/0,98).
CORRECTION_GROUPS = [
    {"name": "Все полисы test", "policies": 101384, "claims": 3901, "glm": 3948, "cann": 3917},
    {"name": "Сеть снизила формулу (поправка < ×0,7)", "policies": 9107, "claims": 260, "glm": 446, "cann": 270},
    {"name": "Сеть подняла формулу в 1,5–2,5 раза", "policies": 3592, "claims": 344, "glm": 171, "cann": 311},
    {"name": "Сеть подняла формулу больше чем в 2,5 раза", "policies": 793, "claims": 142, "glm": 41, "cann": 145},
    {"name": "Водители 51–70 лет, BM 51–70", "policies": 3755, "claims": 266, "glm": 161, "cann": 233},
    {"name": "Водители 71+, BM 51–70", "policies": 619, "claims": 64, "glm": 32, "cann": 58},
    {"name": "Молодые 18–20 лет", "policies": 1077, "claims": 93, "glm": 95, "cann": 92},
]


def write(models_dir: str | Path = "models", reports_dir: str | Path = "reports") -> Path:
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    card = json.loads((models_dir / "model_card.json").read_text(encoding="utf-8"))
    out = models_dir / "model_card.md"
    out.write_text(render(card, reports_dir), encoding="utf-8")
    (models_dir / "web_meta.json").write_text(json.dumps(web_meta(reports_dir), ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    return out


if __name__ == "__main__":
    print("written", write())
