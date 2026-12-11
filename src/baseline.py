"""Этап 2: baseline-модели.

E0  константная частота убытков (средняя по train);
E1  GLM Пуассона с логарифмической связью и экспозицией в offset — тарифная формула
    «базовая частота × поправочные коэффициенты по факторам»;
CB  CatBoost с функцией потерь Пуассона — сильный не-нейросетевой ориентир;
SEV GLM Гамма для среднего размера убытка (вместе с частотой даёт чистую премию).

Запуск:
    python -m src.baseline --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import env_info, load_config, resolve, set_seed
from src.data import CAT_FEATURES, load_processed
from src.features import GLM_FREQ_CATS, GLM_SEV_CATS, GLM_SEV_CONT, Preprocessor
from src.metrics import calibration_table, frequency_report, gamma_deviance


# --------------------------------------------------------------------------- GLM
def fit_glm_frequency(prep: Preprocessor, train: pd.DataFrame):
    import statsmodels.api as sm

    X = prep.glm_matrix(train, GLM_FREQ_CATS)
    model = sm.GLM(train["ClaimNb"].to_numpy(float), X, family=sm.families.Poisson(), offset=np.log(train["Exposure"].to_numpy()))
    return model.fit()


def glm_predict(params: pd.Series, X: pd.DataFrame) -> np.ndarray:
    """exp(X·β): прогноз частоты (на год) или среднего убытка."""
    return np.exp(X[params.index].to_numpy() @ params.to_numpy())


def factor_table(result) -> pd.DataFrame:
    """Таблица тарифных коэффициентов: exp(β) с 95 % доверительным интервалом."""
    ci = result.conf_int()
    t = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "p_value": result.pvalues,
            "factor": np.exp(result.params),
            "factor_low": np.exp(ci[0]),
            "factor_high": np.exp(ci[1]),
        }
    )
    t.index.name = "term"
    return t


def save_glm(path: Path, params: pd.Series, extra: dict[str, Any] | None = None) -> None:
    payload = {"columns": params.index.tolist(), "params": params.tolist(), **(extra or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- тяжесть
def severity_data(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    part = df[df["NSev"] > 0]
    return part, (part["ClaimAmount"] / part["NSev"]).to_numpy(), part["NSev"].to_numpy(float)


def fit_glm_severity(prep: Preprocessor, train: pd.DataFrame, cap_quantile: float):
    """GLM Гамма для среднего убытка. Крупные убытки ограничиваются сверху, а их превышение
    возвращается в модель равномерной поправкой (large-loss loading), чтобы сохранить общий уровень."""
    import statsmodels.api as sm

    part, y, w = severity_data(train)
    cap = float(np.quantile(y, cap_quantile))
    y_cap = np.minimum(y, cap)
    loading = float((w * y).sum() / (w * y_cap).sum())
    X = prep.glm_matrix(part, GLM_SEV_CATS, GLM_SEV_CONT)
    family = sm.families.Gamma(link=sm.families.links.Log())
    result = sm.GLM(y_cap, X, family=family, var_weights=w).fit()
    return result, cap, loading


def severity_report(y: np.ndarray, pred: np.ndarray, w: np.ndarray, cap: float, loading: float) -> dict[str, float]:
    """Метрики размера убытка.

    *_capped — на ограниченных суммах (без крупнейших убытков) и прогнозе без поправки:
    показывают, различает ли модель полисы. Без суффикса — на исходных суммах.
    """
    y_cap, pred_cap = np.minimum(y, cap), pred / loading
    return {
        "mae": float(np.average(np.abs(y - pred), weights=w)),
        "rmse": float(np.sqrt(np.average((y - pred) ** 2, weights=w))),
        "ae_ratio": float((w * y).sum() / (w * pred).sum()),
        "gamma_deviance_capped": gamma_deviance(y_cap, pred_cap, w),
        "ae_ratio_capped": float((w * y_cap).sum() / (w * pred_cap).sum()),
    }


# --------------------------------------------------------------------------- CatBoost
def catboost_pool(prep: Preprocessor, df: pd.DataFrame, with_offset: bool):
    from catboost import Pool

    return Pool(
        prep.tree_frame(df),
        label=df["ClaimNb"].to_numpy(),
        cat_features=CAT_FEATURES,
        baseline=np.log(df["Exposure"].to_numpy()) if with_offset else None,
    )


def fit_catboost(prep: Preprocessor, train: pd.DataFrame, val: pd.DataFrame, params: dict[str, Any], seed: int):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        loss_function="Poisson",
        eval_metric="Poisson",
        random_seed=seed,
        iterations=params["iterations"],
        learning_rate=params["learning_rate"],
        depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"],
        early_stopping_rounds=params["early_stopping_rounds"],
        use_best_model=True,
        verbose=200,
        allow_writing_files=False,
    )
    model.fit(catboost_pool(prep, train, True), eval_set=catboost_pool(prep, val, True))
    return model


def catboost_predict_freq(model, prep: Preprocessor, df: pd.DataFrame) -> np.ndarray:
    """Прогноз частоты на год: пул без offset, exp от выхода модели."""
    return model.predict(catboost_pool(prep, df, False), prediction_type="Exponent")


# --------------------------------------------------------------------------- пайплайн
def run_baselines(cfg: dict[str, Any]) -> dict[str, Any]:
    set_seed(cfg["seed"])
    df, _ = load_processed(load_config(cfg["data_config"]))
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    models_dir, reports_dir = resolve(cfg["models_dir"]), resolve(cfg["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    prep = Preprocessor().fit(train)
    prep.save(models_dir / "preprocessor.json")

    y_val, e_val = val["ClaimNb"].to_numpy(float), val["Exposure"].to_numpy()
    rows, preds, timings = [], {}, {}

    # E0 — константа
    t0 = time.perf_counter()
    freq_const = float(train["ClaimNb"].sum() / train["Exposure"].sum())
    timings["E0_constant"] = time.perf_counter() - t0
    mu_null = np.full(len(val), freq_const) * e_val
    preds["E0_constant"] = np.full(len(val), freq_const)

    # E1 — GLM Пуассона
    t0 = time.perf_counter()
    glm = fit_glm_frequency(prep, train)
    timings["E1_glm_poisson"] = time.perf_counter() - t0
    preds["E1_glm_poisson"] = glm_predict(glm.params, prep.glm_matrix(val, GLM_FREQ_CATS))
    save_glm(models_dir / "glm_freq.json", glm.params, {"cats": GLM_FREQ_CATS})
    factor_table(glm).to_csv(reports_dir / "glm_freq_factors.csv", encoding="utf-8")

    # CB — CatBoost
    t0 = time.perf_counter()
    cb = fit_catboost(prep, train, val, cfg["catboost"], cfg["seed"])
    timings["CB_catboost"] = time.perf_counter() - t0
    preds["CB_catboost"] = catboost_predict_freq(cb, prep, val)
    cb.save_model(str(models_dir / "catboost_freq.cbm"))

    n_params = {"E0_constant": 1, "E1_glm_poisson": int(len(glm.params)), "CB_catboost": int(cb.tree_count_)}
    for name, freq in preds.items():
        rows.append({"model": name, "split": "val", **frequency_report(y_val, freq * e_val, e_val, mu_null),
                     "n_params": n_params[name], "fit_seconds": round(timings[name], 2)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(reports_dir / "baseline_metrics.csv", index=False, encoding="utf-8")

    calib = {name: calibration_table(y_val, freq * e_val, e_val) for name, freq in preds.items() if name != "E0_constant"}
    pd.concat(calib, names=["model"]).to_csv(reports_dir / "baseline_calibration.csv", encoding="utf-8")

    # Тяжесть убытка
    sev, cap, loading = fit_glm_severity(prep, train, cfg["severity"]["cap_quantile"])
    save_glm(models_dir / "glm_sev.json", sev.params, {"cats": GLM_SEV_CATS, "cont": GLM_SEV_CONT, "cap": cap, "large_loss_loading": loading})
    factor_table(sev).to_csv(reports_dir / "glm_sev_factors.csv", encoding="utf-8")
    sev_train_part, sev_train_y, sev_train_w = severity_data(train)
    sev_val_part, sev_y, sev_w = severity_data(val)
    sev_pred = glm_predict(sev.params, prep.glm_matrix(sev_val_part, GLM_SEV_CATS, GLM_SEV_CONT)) * loading
    sev_const = float((sev_train_w * sev_train_y).sum() / sev_train_w.sum())
    sev_rows = pd.DataFrame([
        {"model": "constant_mean", **severity_report(sev_y, np.full(len(sev_y), sev_const), sev_w, cap, loading)},
        {"model": "glm_gamma", **severity_report(sev_y, sev_pred, sev_w, cap, loading)},
    ])
    big = sev_train_y >= cap
    large_losses = {"n_above_cap": int(big.sum()), "max_claim": float(sev_train_y.max()),
                    "share_of_amount_above_cap": float((sev_train_w[big] * (sev_train_y[big] - cap)).sum() / (sev_train_w * sev_train_y).sum())}
    sev_rows.to_csv(reports_dir / "baseline_severity_metrics.csv", index=False, encoding="utf-8")

    # Прогнозы на validation — для графиков и сравнения с нейросетями
    pred_dir = reports_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    val_pred = pd.DataFrame({"IDpol": val["IDpol"].to_numpy(), "ClaimNb": y_val, "Exposure": e_val, **{f"freq_{k}": v for k, v in preds.items()}})
    val_pred.to_parquet(pred_dir / "val_baselines.parquet", index=False)

    run = {
        "config": cfg,
        "env": env_info(),
        "train_rows": len(train),
        "val_rows": len(val),
        "freq_constant": freq_const,
        "glm_freq": {"n_params": len(glm.params), "aic": float(glm.aic), "deviance_train": float(glm.deviance), "converged": bool(glm.converged)},
        "catboost": {"best_iteration": int(cb.get_best_iteration()), "trees": int(cb.tree_count_)},
        "severity": {"cap": cap, "large_loss_loading": loading, "constant_mean": sev_const, "converged": bool(sev.converged), **large_losses},
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
    }
    with open(reports_dir / "baseline_run.json", "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=2, default=str)

    return {"metrics": metrics, "severity_metrics": sev_rows, "calibration": calib, "predictions": val_pred,
            "glm": glm, "severity": sev, "catboost": cb, "prep": prep, "run": run}


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline-модели частоты и тяжести убытков")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    out = run_baselines(load_config(args.config))
    print(out["metrics"].to_string(index=False))
    print(out["severity_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
