import json

import pandas as pd

from src.config import load_config
from src.reproduce import REFERENCE, compare, current_metrics
from src.tune import START_ROUND_2, experiment, suggest_round2


class FixedTrial:
    """Замена optuna.Trial: возвращает заданные параметры."""

    def __init__(self, params):
        self.params = params

    def suggest_int(self, name, *a, **k):
        return self.params[name]

    suggest_float = suggest_categorical = suggest_int


def test_saved_results_match_reference():
    table = compare(json.loads(REFERENCE.read_text(encoding="utf-8")), current_metrics())
    assert len(table) == 18 and (table["итог"] == "совпало").all()


def test_compare_marks_large_and_missing_values():
    ref = {"m": {"poisson_deviance": 0.2348, "d2": 0.0636, "gini": 0.3289}}
    now = {"m": {"poisson_deviance": 0.2350, "d2": 0.0500}}
    assert compare(ref, now)["итог"].tolist() == ["в допуске", "НЕ СОВПАЛО", "НЕ СОВПАЛО"]


def test_final_config_is_best_trial_of_round_2():
    """Параметры итоговой сети в train.yaml — ровно лучший вариант второго круга Optuna."""
    trials = pd.read_csv("reports/e5_search/optuna2_trials.csv")
    best = trials.loc[trials["value"].idxmin()]
    params = {k: best[f"params_{k}"] for k in START_ROUND_2}
    cfg = load_config("configs/train.yaml")
    tuned = experiment(cfg["defaults"], suggest_round2(FixedTrial(params)), "E5_cann_ple")
    final = {**cfg["defaults"], **next(e for e in cfg["experiments"] if e["name"] == cfg["final_experiment"])}
    assert tuned == final
