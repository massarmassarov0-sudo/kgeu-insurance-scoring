"""Подбор гиперпараметров CANN в Optuna — так получены параметры E5 из configs/train.yaml.

Целевое значение — пуассоновская девиация на validation; test не используется.
    круг 1: 40 вариантов, широкий поиск, одна сеть на вариант (seed 42);
    круг 2: 30 вариантов вокруг победителя первого круга, среднее по двум seed (42 и 43).

Запуск (нужны данные и GLM: python -m src.data, python -m src.baseline):
    python -m src.tune --round 1
    python -m src.tune --round 2

Протокол исходного поиска — reports/e5_search/. Новые запуски пишутся в reports/tune/, протокол не меняется.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from src.config import load_config, resolve

ROUNDS = {1: {"trials": 40, "sampler_seed": 42, "seeds": [42]},
          2: {"trials": 30, "sampler_seed": 7, "seeds": [42, 43]}}

# Победитель первого круга (округлённо) — с него начинается второй
START_ROUND_2 = {"n_layers": 1, "width": 64, "dropout": 0.29, "lr": 1.05e-3, "weight_decay": 4e-5,
                 "num_enc": "ple", "ple_bins": 32, "ple_dim": 8}


def suggest_round1(trial) -> dict[str, Any]:
    """Широкий поиск: размер сети, регуляризация, шаг, batch, способ кодирования чисел."""
    n_layers = trial.suggest_int("n_layers", 1, 3)
    width = trial.suggest_categorical("width", [32, 64, 128, 256])
    return {
        "hidden": [max(16, width // (2 ** i)) for i in range(n_layers)],
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "emb_dim": trial.suggest_categorical("emb_dim", [2, 4, 8]),
        "num_enc": trial.suggest_categorical("num_enc", ["std", "ple", "both"]),
        "ple_bins": trial.suggest_categorical("ple_bins", [8, 16, 32]),
        "batch_size": trial.suggest_categorical("batch_size", [1024, 2048, 4096]),
        "max_epochs": 40, "patience": 6,
    }


def suggest_round2(trial) -> dict[str, Any]:
    """Узкий поиск вокруг победителя: границы dropout и числа интервалов расширены."""
    n_layers = trial.suggest_int("n_layers", 1, 2)
    width = trial.suggest_categorical("width", [64, 128, 256])
    return {
        "hidden": [width] if n_layers == 1 else [width, width // 2],
        "dropout": trial.suggest_float("dropout", 0.2, 0.5),
        "lr": trial.suggest_float("lr", 5e-4, 2e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "num_enc": trial.suggest_categorical("num_enc", ["ple", "both"]),
        "ple_bins": trial.suggest_categorical("ple_bins", [32, 48, 64, 96]),
        "ple_dim": trial.suggest_categorical("ple_dim", [8, 16]),
        "max_epochs": 60, "patience": 8,
    }


SUGGEST = {1: suggest_round1, 2: suggest_round2}


def experiment(defaults: dict[str, Any], params: dict[str, Any], name: str) -> dict[str, Any]:
    """Полная конфигурация для train_one: значения по умолчанию + CANN + предложение Optuna."""
    return {**defaults, "cann": True, "glm_trainable": True, **params, "name": name}


def run(round_no: int, n_trials: int | None = None, config: str = "configs/train.yaml") -> dict[str, Any]:
    import optuna
    import torch

    from src.train import prepare_data, train_one

    spec = ROUNDS[round_no]
    cfg = load_config(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_data(cfg, device)

    def objective(trial) -> float:
        exp = experiment(cfg["defaults"], SUGGEST[round_no](trial), f"optuna{round_no}_{trial.number}")
        devs = []
        for seed in spec["seeds"]:
            _, hist, _ = train_one(exp, seed, data["train"], data["val"], data["prep"], data["glm_params"],
                                   data["freq_const"], device)
            devs.append(float(hist["val_deviance"].min()))
        trial.set_user_attr("experiment", exp)
        trial.set_user_attr("devs", devs)
        return float(np.mean(devs))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=spec["sampler_seed"]))
    if round_no == 2:
        study.enqueue_trial(START_ROUND_2)
    study.optimize(objective, n_trials=n_trials or spec["trials"])

    out = resolve(cfg["reports_dir"]) / "tune"
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / f"round{round_no}_trials.csv", index=False)
    best = {"value": study.best_value, **study.best_trial.user_attrs}
    (out / f"round{round_no}_best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Подбор гиперпараметров CANN в Optuna")
    ap.add_argument("--round", type=int, choices=[1, 2], required=True, help="круг поиска")
    ap.add_argument("--trials", type=int, default=None, help="число вариантов (по умолчанию 40 и 30)")
    a = ap.parse_args()
    print(json.dumps(run(a.round, a.trials), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
