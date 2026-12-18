"""Таблицы для отчёта по результатам этапов 2–3 (без переобучения).

    python -m src.report_tables

reports/experiments_table.csv   — все эксперименты: гиперпараметры и метрики на validation
reports/final_architecture.csv  — итоговая модель: архитектура и параметры обучения
"""

from __future__ import annotations

import json

import pandas as pd

from src.config import load_config, resolve

EMB_DIMS = {"Area": 6, "VehBrand": 11, "VehGas": 2, "Region": 22}  # число значений категорий в train


def _numbers(exp: dict) -> str:
    enc = exp.get("num_enc", "std")
    if enc == "std":
        return "как есть"
    ple = f"PLE {exp['ple_bins']}×{exp.get('ple_dim', 8)}"
    return ple if enc == "ple" else "как есть + " + ple


def _arch(exp: dict) -> dict[str, str]:
    kind = "CANN" if exp["cann"] else "MLP"
    glm = ("дообучается" if exp["glm_trainable"] else "заморожена") if exp["cann"] else "—"
    emb = "one-hot" if exp["emb_dim"] == 0 else f"эмбеддинги {exp['emb_dim']}"
    return {"model": kind, "hidden": " → ".join(str(h) for h in exp["hidden"]), "numbers": _numbers(exp), "categories": emb,
            "dropout": exp["dropout"], "glm_part": glm, "lr": exp["lr"], "batch_size": exp["batch_size"],
            "weight_decay": exp["weight_decay"]}


def _num(x: float) -> str:
    return f"{x:.2g}".replace(".", ",")


def experiment_description(exp: dict, defaults: dict) -> str:
    """Короткое русское описание эксперимента: тип модели и отличия от настроек по умолчанию."""
    parts = []
    if exp["cann"]:
        parts.append("CANN, формула " + ("дообучается" if exp["glm_trainable"] else "заморожена"))
    else:
        parts.append("обычная сеть")
    if exp.get("num_enc", "std") != "std":
        parts.append(("числа + " if exp["num_enc"] == "both" else "числа через ") + f"PLE {exp['ple_bins']}")
    if exp["hidden"] != defaults["hidden"]:
        parts.append("слои " + "→".join(str(h) for h in exp["hidden"]))
    if exp["dropout"] != defaults["dropout"]:
        parts.append(f"dropout {_num(exp['dropout'])}")
    if exp["emb_dim"] == 0:
        parts.append("one-hot вместо эмбеддингов")
    elif exp["emb_dim"] != defaults["emb_dim"]:
        parts.append(f"эмбеддинги {exp['emb_dim']}")
    if exp["lr"] != defaults["lr"] or "lr" in exp["name"]:
        parts.append(f"шаг {_num(exp['lr'])}")
    if exp["batch_size"] != defaults["batch_size"]:
        parts.append(f"batch {exp['batch_size']}")
    if exp["weight_decay"] != defaults["weight_decay"]:
        parts.append(f"штраф весов ×{_num(exp['weight_decay'] / defaults['weight_decay'])}")
    if len(parts) == 1 and not exp["cann"]:
        parts.append("всё по умолчанию")
    return ", ".join(parts)


def experiment_labels(train_cfg: dict) -> dict[str, str]:
    """Подписи для графиков: «код эксперимента» + строка с русским описанием."""
    d = train_cfg["defaults"]
    return {e["name"]: f"{e['name']}\n{experiment_description({**d, **e}, d)}" for e in train_cfg["experiments"]}


def experiments_table(train_cfg: dict, reports_dir) -> pd.DataFrame:
    exps = {e["name"]: {**train_cfg["defaults"], **e} for e in train_cfg["experiments"]}
    runs = pd.read_csv(reports_dir / "experiments_runs.csv")
    ens_path = reports_dir / "experiments_ensembles.csv"
    ens = pd.read_csv(ens_path).set_index("experiment") if ens_path.exists() else pd.DataFrame()
    g = runs.groupby("experiment")
    rows = []
    for name in exps:
        if name not in g.groups:
            continue
        r = g.get_group(name)
        rows.append({
            "experiment": name, **_arch(exps[name]),
            "n_params": int(r["n_params"].iloc[0]),
            "best_epoch_mean": round(r["best_epoch"].mean(), 1),
            "fit_seconds_mean": round(r["fit_seconds"].mean(), 1),
            "deviance_mean": r["poisson_deviance"].mean(), "deviance_std": r["poisson_deviance"].std(),
            "d2_mean": r["d2"].mean(), "gini_mean": r["gini"].mean(), "ae_ratio_mean": r["ae_ratio"].mean(),
            "ensemble_deviance": ens["poisson_deviance"].get(name) if len(ens) else None,
            "ensemble_d2": ens["d2"].get(name) if len(ens) else None,
            "ensemble_gini": ens["gini"].get(name) if len(ens) else None,
        })
    base = pd.read_csv(reports_dir / "baseline_metrics.csv")
    names = {"E0_constant": "константа", "E1_glm_poisson": "GLM Пуассона", "CB_catboost": "CatBoost"}
    for _, b in base.iterrows():
        rows.append({"experiment": b["model"], "model": names.get(b["model"], b["model"]),
                     "n_params": int(b["n_params"]), "fit_seconds_mean": b["fit_seconds"],
                     "deviance_mean": b["poisson_deviance"], "d2_mean": b["d2"], "gini_mean": b["gini"],
                     "ae_ratio_mean": b["ae_ratio"]})
    return pd.DataFrame(rows)


def final_architecture(train_cfg: dict, models_dir, reports_dir) -> pd.DataFrame:
    with open(models_dir / "model_selection.json", encoding="utf-8") as f:
        sel = json.load(f)
    exp = {**train_cfg["defaults"], **next(e for e in train_cfg["experiments"] if e["name"] == sel["experiment"])}
    runs = pd.read_csv(reports_dir / "experiments_runs.csv")
    n_params = int(runs.loc[runs["experiment"] == sel["experiment"], "n_params"].iloc[0])
    with open(models_dir / "glm_freq.json", encoding="utf-8") as f:
        n_glm = len(json.load(f)["params"])
    emb_desc = ", ".join(f"{k} {v}→{max(1, min(exp['emb_dim'], v))}" for k, v in EMB_DIMS.items())
    enc = exp.get("num_enc", "std")
    n_emb = sum(max(1, min(exp["emb_dim"], v)) for v in EMB_DIMS.values())
    n_inputs = (5 if enc in ("std", "both") else 0) + n_emb + (5 * exp.get("ple_dim", 8) if enc != "std" else 0)
    ple_row = "—"
    if enc != "std":
        import torch

        ckpt = torch.load(models_dir / "experiments" / f"{sel['run_ids'][0]}.pt", map_location="cpu", weights_only=False)
        bins = [len(e) - 1 for e in ckpt["net_config"]["ple_edges"]]
        names = ["VehPower", "VehAge", "DrivAge", "log BM", "log Density"]
        ple_row = (f"каждое из 5 чисел раскладывается по интервалам (квантили train, до {exp['ple_bins']}; фактически "
                   + ", ".join(f"{n} {b}" for n, b in zip(names, bins))
                   + f"), затем Linear + ReLU → {exp.get('ple_dim', 8)} чисел; "
                   + ("исходные числа тоже подаются" if enc == "both" else "исходные числа не подаются"))
    hidden = " → ".join(f"{h} (ReLU)" for h in exp["hidden"])
    m = sel["val_metrics"]
    rows = [
        ("Тип модели", f"{'CANN: тарифная формула GLM + MLP-поправка' if exp['cann'] else 'MLP'}; "
                       f"{'ансамбль из ' + str(len(sel['seeds'])) + ' сетей (seed ' + ', '.join(map(str, sel['seeds'])) + ')' if sel['type'] == 'ensemble' else 'одна сеть'}"),
        ("Выход", "η = log(ожидаемой частоты убытков в год); μ = exp(η) · экспозиция"),
        ("Числовые входы", "5: VehPower, VehAge, DrivAge, log(BonusMalus), log(Density) — стандартизация по train"),
        ("Кодирование чисел (PLE)", ple_row),
        ("Категориальные входы", f"4 эмбеддинга (значений → размерность): {emb_desc}; +1 индекс «неизвестно»"),
        ("Размер входа MLP", str(n_inputs)),
        ("Скрытые слои", hidden),
        ("Выходной слой", "1 нейрон, линейный; в начале обучения веса = 0 (старт с GLM)" if exp["cann"] else "1 нейрон, линейный"),
        ("GLM-часть", f"{n_glm} коэффициентов, {'дообучаются' if exp['glm_trainable'] else 'заморожены'}" if exp["cann"] else "—"),
        ("Обучаемых параметров (одна сеть)", f"{n_params:,}".replace(",", " ")),
        ("Функция потерь", "пуассоновская (PoissonNLLLoss, log-вход), offset = log(экспозиции)"),
        ("Оптимизатор", f"AdamW, lr = {exp['lr']:.3g}, weight decay = {exp['weight_decay']:.2g}"),
        ("Batch", str(exp["batch_size"])),
        ("Scheduler", f"ReduceLROnPlateau: ×{exp['lr_factor']} после {exp['lr_patience']} эпох без улучшения"),
        ("Early stopping", f"{exp['patience']} эпох без улучшения девиации на validation, максимум {exp['max_epochs']}"),
        ("Dropout", f"{exp['dropout']:.2f}"),
        ("Девиация на validation", f"{m['poisson_deviance']:.5f}"),
        ("D² / Gini / A/E на validation", f"{m['d2']:.4f} / {m['gini']:.4f} / {m['ae_ratio']:.4f}"),
    ]
    return pd.DataFrame(rows, columns=["Параметр", "Значение"])


def main() -> None:
    cfg = load_config("configs/train.yaml")
    reports_dir, models_dir = resolve(cfg["reports_dir"]), resolve(cfg["models_dir"])
    t = experiments_table(cfg, reports_dir)
    t.to_csv(reports_dir / "experiments_table.csv", index=False, encoding="utf-8")
    a = final_architecture(cfg, models_dir, reports_dir)
    a.to_csv(reports_dir / "final_architecture.csv", index=False, encoding="utf-8")
    print(a.to_string(index=False))


if __name__ == "__main__":
    main()
