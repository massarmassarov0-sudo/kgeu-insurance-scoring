"""Этап 4: итоговая оценка на test, анализ ошибок, интерпретация, справедливость.

Test-выборка используется здесь впервые и один раз. Модели и гиперпараметры
зафиксированы на этапах 2–3 по validation; по результатам test ничего не меняется.

Что считается:
    1. Метрики частоты всех моделей (E0, E1 GLM, E2 MLP, E3 CANN — итоговая, CatBoost)
       и 95 % доверительные интервалы bootstrap (по группам полисов).
    2. Калибровка по децилям, кривые Лоренца.
    3. Анализ ошибок: примеры полисов с разбором причин и точность по сегментам.
    4. Интерпретация: SHAP, permutation importance, графики частичной зависимости.
    5. Справедливость: точность и премия по возрасту, региону, типу местности, топливу;
       эксперимент «без запрещённого признака» (GLM без возраста и/или региона).
    6. Размер убытка и чистая премия на test.

Запуск:
    python -m src.evaluate --config configs/evaluate.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.special import xlogy

from src.baseline import glm_predict, severity_data, severity_report
from src.config import env_info, load_config, resolve, set_seed
from src.data import CAT_FEATURES, FEATURES, group_ids, load_processed
from src.features import GLM_CONT, GLM_FREQ_CATS, GLM_SEV_CATS, GLM_SEV_CONT, Preprocessor, base_features
from src.metrics import calibration_table, frequency_report, gini, poisson_deviance
from src.model import EnsembleNet, count_parameters
from src.train import load_model

FINAL = "CANN_final"
LABELS = {
    "E0_constant": "E0 константа",
    "E1_glm_poisson": "E1 GLM Пуассона",
    "E2_mlp_ensemble": "E2 MLP (ансамбль 3 seed)",
    FINAL: "CANN с PLE — итоговая (ансамбль 3 seed)",
    "CB_catboost": "CatBoost",
}
KEY_MODELS = ["E1_glm_poisson", FINAL, "CB_catboost"]   # для интерпретации и fairness
RAW = FEATURES                                          # исходные признаки полиса
BM_BANDS = ([0, 50, 70, 90, 100, 125, np.inf], ["50", "51-70", "71-90", "91-100", "101-125", "126+"])
SEGMENT_VARS = ["DrivAgeG", "BMband", "Region", "Area", "VehGas", "VehPowerG", "VehBrand"]
FAIRNESS_VARS = ["DrivAgeG", "Region", "Area", "VehGas"]

Predictor = Callable[[pd.DataFrame], np.ndarray]


# --------------------------------------------------------------------------- модели
def nn_freq(model: torch.nn.Module, prep: Preprocessor, df: pd.DataFrame, glm_columns: list[str],
            batch: int = 65536) -> np.ndarray:
    """Частота убытков в год по нейросети (MLP или CANN) для произвольной таблицы полисов."""
    x_num, x_cat = prep.nn_arrays(df)
    x_glm = np.ascontiguousarray(prep.glm_matrix(df, GLM_FREQ_CATS)[glm_columns].to_numpy(np.float32))
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(df), batch):
            eta = model(torch.from_numpy(x_num[i:i + batch]), torch.from_numpy(x_cat[i:i + batch]),
                        torch.from_numpy(x_glm[i:i + batch]))
            out.append(torch.exp(eta).numpy())
    return np.concatenate(out).astype(float)


def cb_freq(model, prep: Preprocessor, df: pd.DataFrame) -> np.ndarray:
    from catboost import Pool

    return model.predict(Pool(prep.tree_frame(df), cat_features=CAT_FEATURES), prediction_type="Exponent")


def _best_e2(models_dir: Path, reports_dir: Path) -> tuple[torch.nn.Module | None, str | None]:
    """Ансамбль лучшей по validation конфигурации MLP (E2) — ступень лестницы моделей."""
    summary_path, runs_path = reports_dir / "experiments_summary.csv", reports_dir / "experiments_runs.csv"
    if not (summary_path.exists() and runs_path.exists()):
        return None, None
    summary = pd.read_csv(summary_path)
    e2 = summary[summary["experiment"].str.startswith("E2_")].sort_values("deviance_mean")
    if e2.empty:
        return None, None
    name = e2.iloc[0]["experiment"]
    runs = pd.read_csv(runs_path)
    seeds = sorted(int(s) for s in runs.loc[runs["experiment"] == name, "seed"])
    paths = [models_dir / "experiments" / f"{name}_seed{s}.pt" for s in seeds]
    if not paths or not all(p.exists() for p in paths):
        return None, name
    nets = [load_model(p)[0] for p in paths]
    return (EnsembleNet(nets).eval() if len(nets) > 1 else nets[0]), name


def load_models(models_dir: Path, reports_dir: Path, prep: Preprocessor, train: pd.DataFrame) -> tuple[dict[str, Predictor], dict]:
    """Все модели лестницы как функции «таблица полисов → частота в год»."""
    from catboost import CatBoostRegressor

    with open(models_dir / "glm_freq.json", encoding="utf-8") as f:
        glm_json = json.load(f)
    glm_params = pd.Series(glm_json["params"], index=glm_json["columns"])
    cols = glm_json["columns"]
    freq_const = float(train["ClaimNb"].sum() / train["Exposure"].sum())
    cb = CatBoostRegressor()
    cb.load_model(str(models_dir / "catboost_freq.cbm"))
    final, _ = load_model(models_dir / "model.pt")
    with open(models_dir / "model_selection.json", encoding="utf-8") as f:
        selection = json.load(f)
    e2, e2_name = _best_e2(models_dir, reports_dir)

    predictors: dict[str, Predictor] = {
        "E0_constant": lambda df: np.full(len(df), freq_const),
        "E1_glm_poisson": lambda df: glm_predict(glm_params, prep.glm_matrix(df, GLM_FREQ_CATS)),
    }
    n_params = {"E0_constant": 1, "E1_glm_poisson": len(glm_params)}
    if e2 is not None:
        predictors["E2_mlp_ensemble"] = lambda df: nn_freq(e2, prep, df, cols)
        n_params["E2_mlp_ensemble"] = count_parameters(e2)
    predictors[FINAL] = lambda df: nn_freq(final, prep, df, cols)
    n_params[FINAL] = count_parameters(final)
    predictors["CB_catboost"] = lambda df: cb_freq(cb, prep, df)
    n_params["CB_catboost"] = int(cb.tree_count_)

    members = {}
    if isinstance(final, EnsembleNet):
        for seed, net in zip(selection["seeds"], final.members):
            members[f"сеть seed {seed}"] = (lambda n: (lambda df: nn_freq(n, prep, df, cols)))(net)

    info = {"freq_const": freq_const, "glm_params": glm_params, "glm_columns": cols, "n_params": n_params,
            "selection": selection, "e2_experiment": e2_name, "members": members}
    return predictors, info


# --------------------------------------------------------------------------- метрики и bootstrap
def deviance_terms(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Вклад каждого полиса в пуассоновскую девиацию (среднее ×2 = poisson_deviance)."""
    mu = np.clip(mu, 1e-12, None)
    return xlogy(y, y / mu) - (y - mu)


def bootstrap_metrics(y: np.ndarray, e: np.ndarray, freqs: dict[str, np.ndarray], mu_null: np.ndarray,
                      groups: pd.Series, n_boot: int, rng: np.random.Generator, ref: str = FINAL) -> pd.DataFrame:
    """95 % доверительные интервалы метрик и разностей с итоговой моделью.

    Выборки с возвращением делаются по группам одинаковых полисов (как при разбиении),
    поэтому повторы одного страхователя не считаются независимыми наблюдениями.
    """
    codes, uniques = pd.factorize(groups)
    n_groups = len(uniques)
    terms = {k: deviance_terms(y, f * e) for k, f in freqs.items()}
    t_null = deviance_terms(y, mu_null)
    metrics = ("poisson_deviance", "d2", "gini", "ae_ratio")
    boot = {m: {k: np.empty(n_boot) for k in freqs} for m in metrics}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[codes].astype(float)
        sw, null = w.sum(), w @ t_null
        for k, f in freqs.items():
            dev = w @ terms[k]
            boot["poisson_deviance"][k][b] = 2.0 * dev / sw
            boot["d2"][k][b] = 1.0 - dev / null
            boot["gini"][k][b] = gini(y, f, e, weights=w)
            boot["ae_ratio"][k][b] = (w @ y) / (w @ (f * e))

    rows = []
    for k, f in freqs.items():
        full = frequency_report(y, f * e, e, mu_null)
        for m in metrics:
            v, r = boot[m][k], boot[m][ref]
            diff = v - r
            if m == "poisson_deviance":
                ref_better = float(np.mean(r < v))
            elif m in ("d2", "gini"):
                ref_better = float(np.mean(r > v))
            else:
                ref_better = np.nan
            rows.append({
                "model": k, "metric": m, "estimate": full[m],
                "ci_low": float(np.quantile(v, 0.025)), "ci_high": float(np.quantile(v, 0.975)),
                "diff_vs_final": full[m] - frequency_report(y, freqs[ref] * e, e, mu_null)[m],
                "diff_ci_low": float(np.quantile(diff, 0.025)), "diff_ci_high": float(np.quantile(diff, 0.975)),
                "share_final_better": ref_better if k != ref else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- сегменты и fairness
def segment_frame(df: pd.DataFrame) -> pd.DataFrame:
    b = base_features(df)
    return pd.DataFrame({
        "DrivAgeG": b["DrivAgeG"],
        "BMband": pd.cut(df["BonusMalus"], BM_BANDS[0], labels=BM_BANDS[1]).astype(str),
        "Region": df["Region"].astype(str),
        "Area": df["Area"].astype(str),
        "VehGas": df["VehGas"].astype(str),
        "VehPowerG": b["VehPowerG"],
        "VehBrand": df["VehBrand"].astype(str),
    }, index=df.index)


def poisson_ae_ci(observed: float, expected: float, level: float = 0.95) -> tuple[float, float]:
    """Точный доверительный интервал для A/E (фактическое число убытков — пуассоновское)."""
    a = (1 - level) / 2
    lo = stats.chi2.ppf(a, 2 * observed) / 2 if observed > 0 else 0.0
    hi = stats.chi2.ppf(1 - a, 2 * (observed + 1)) / 2
    return float(lo / expected), float(hi / expected)


def segment_table(seg: pd.DataFrame, y: np.ndarray, e: np.ndarray, mus: dict[str, np.ndarray], var: str) -> pd.DataFrame:
    """Факт и прогноз по уровням признака: частота, A/E с 95 % интервалом."""
    g = pd.DataFrame({"level": seg[var].to_numpy(), "y": y, "e": e, **{f"mu_{k}": v for k, v in mus.items()}})
    g = g.groupby("level").sum()
    total_e = g["e"].sum()
    rows = []
    for level, r in g.iterrows():
        for k in mus:
            lo, hi = poisson_ae_ci(r["y"], r[f"mu_{k}"])
            ae = r["y"] / r[f"mu_{k}"]
            rows.append({"variable": var, "level": level, "exposure": r["e"], "exposure_share": r["e"] / total_e,
                         "claims": int(round(r["y"])), "freq_observed": r["y"] / r["e"], "model": k,
                         "freq_predicted": r[f"mu_{k}"] / r["e"], "ae_ratio": ae, "ae_low": lo, "ae_high": hi,
                         "significant": bool(hi < 1 or lo > 1)})
    return pd.DataFrame(rows)


def fairness_summary(seg_tab: pd.DataFrame, min_share: float = 0.01) -> pd.DataFrame:
    """Насколько неравномерно модель ошибается между группами одного признака."""
    rows = []
    for (var, model), part in seg_tab.groupby(["variable", "model"], sort=False):
        big = part[part["exposure_share"] >= min_share]
        rows.append({
            "variable": var, "model": model, "n_groups": len(part),
            "groups_significant": int(part["significant"].sum()),
            "max_abs_ae_dev": float((big["ae_ratio"] - 1).abs().max()),
            "weighted_abs_ae_dev": float(np.average((part["ae_ratio"] - 1).abs(), weights=part["exposure"])),
            "pred_freq_max_min_ratio": float(big["freq_predicted"].max() / big["freq_predicted"].min()),
            "obs_freq_max_min_ratio": float(big["freq_observed"].max() / big["freq_observed"].min()),
        })
    return pd.DataFrame(rows)


def fit_glm(prep: Preprocessor, train: pd.DataFrame, cats: list[str], cont: list[str] = GLM_CONT):
    import statsmodels.api as sm

    X = prep.glm_matrix(train, cats, cont)
    return sm.GLM(train["ClaimNb"].to_numpy(float), X, family=sm.families.Poisson(),
                  offset=np.log(train["Exposure"].to_numpy())).fit()


def unaware_experiment(prep: Preprocessor, train: pd.DataFrame, test: pd.DataFrame, seg: pd.DataFrame,
                       mu_null: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """«Справедливость через неосведомлённость»: тарифная формула без возраста и/или региона.

    Показывает, сколько точности стоит исключение признака и как меняется прогноз
    по группам этого признака (часть эффекта перетекает в коррелирующие признаки — прокси).
    """
    variants = {
        "все признаки": GLM_FREQ_CATS,
        "без возраста": [c for c in GLM_FREQ_CATS if c != "DrivAgeG"],
        "без региона": [c for c in GLM_FREQ_CATS if c != "Region"],
        "без возраста и региона": [c for c in GLM_FREQ_CATS if c not in ("DrivAgeG", "Region")],
    }
    y, e = test["ClaimNb"].to_numpy(float), test["Exposure"].to_numpy()
    rows, mus = [], {}
    for name, cats in variants.items():
        res = fit_glm(prep, train, cats)
        freq = glm_predict(res.params, prep.glm_matrix(test, cats))
        mus[name] = freq * e
        rows.append({"variant": name, **frequency_report(y, freq * e, e, mu_null),
                     "n_params": len(res.params), "bm_exponent": float(res.params["logBonusMalus"]),
                     "density_exponent": float(res.params["logDensity"])})
    groups = pd.concat([segment_table(seg, y, e, mus, v) for v in ("DrivAgeG", "Region")], ignore_index=True)
    return pd.DataFrame(rows), groups


# --------------------------------------------------------------------------- анализ ошибок
def glm_drivers(rows: pd.DataFrame, prep: Preprocessor, params: pd.Series, density_ref: float, top: int = 3) -> list[str]:
    """Главные множители тарифной формулы для полиса (относительно базового тарифа).

    Бонус-малус — относительно 50 (максимальная скидка), плотность — относительно медианы train,
    категории — относительно базового уровня (с наибольшей экспозицией).
    """
    X = prep.glm_matrix(rows, GLM_FREQ_CATS)[params.index]
    contrib = X.drop(columns="const") * params.drop("const")
    contrib["logBonusMalus"] -= np.log(50) * params["logBonusMalus"]
    contrib["logDensity"] -= np.log(density_ref) * params["logDensity"]
    out = []
    for idx, r in contrib.iterrows():
        src = rows.loc[idx]
        parts = []
        for term in r.abs().sort_values(ascending=False).index[:top]:
            if abs(r[term]) < 1e-9:
                continue
            label = {"logBonusMalus": f"BM {int(src['BonusMalus'])}",
                     "logDensity": f"плотность {int(src['Density'])}"}.get(term, term)
            parts.append(f"{'↑' if r[term] > 0 else '↓'} {label} ×{np.exp(r[term]):.2f}")
        out.append("; ".join(parts))
    return out


def error_examples(test: pd.DataFrame, freq_final: np.ndarray, freq_glm: np.ndarray, seg: pd.DataFrame,
                   prep: Preprocessor, glm_params: pd.Series, density_ref: float, n_each: int = 5,
                   n_disagree: int = 3, min_exposure: float = 0.5) -> pd.DataFrame:
    """Примеры ошибок итоговой модели с подсказкой о причине.

    A — убыток у полиса с низким прогнозом (наибольший вклад в девиацию);
    B — наибольший прогноз частоты, но убытков нет (полис действовал ≥ min_exposure года);
    C — полисы, где нейросеть сильнее всего изменила прогноз тарифной формулы.
    """
    y, e = test["ClaimNb"].to_numpy(float), test["Exposure"].to_numpy()
    mu, mu_glm = freq_final * e, freq_glm * e
    t = test[["IDpol", *RAW, "Exposure", "ClaimNb", "ClaimAmount"]].copy()
    t["segment"] = (seg["DrivAgeG"] + " / BM " + seg["BMband"]).to_numpy()
    t["freq_final"], t["freq_glm"], t["ratio_cann_glm"] = freq_final, freq_glm, freq_final / freq_glm
    t["expected_final"], t["expected_glm"] = mu, mu_glm
    t["deviance_contrib"] = 2 * deviance_terms(y, mu)
    t["p_at_least_observed"] = stats.poisson.sf(y - 1, mu)   # P(N ≥ факт) по модели
    t["p_zero"] = np.exp(-mu)

    seg_ae = pd.DataFrame({"s": t["segment"].to_numpy(), "y": y, "mu": mu}).groupby("s").sum()
    t["ae_segment"] = t["segment"].map(seg_ae["y"] / seg_ae["mu"]).to_numpy()

    parts = [
        t[y > 0].nlargest(n_each, "deviance_contrib").assign(category="A: убыток при низком прогнозе"),
        t[(y == 0) & (e >= min_exposure)].nlargest(n_each, "freq_final").assign(category="B: высокий прогноз без убытков"),
        t[e >= min_exposure].nlargest(n_disagree, "ratio_cann_glm").assign(category="C: сеть повысила прогноз формулы"),
        t[e >= min_exposure].nsmallest(n_disagree, "ratio_cann_glm").assign(category="C: сеть понизила прогноз формулы"),
    ]
    ex = pd.concat(parts).drop_duplicates("IDpol")
    ex["glm_drivers"] = glm_drivers(ex, prep, glm_params, density_ref)

    def hint(r: pd.Series) -> str:
        seg_note = (f"сегмент {r['segment']} в целом недооценён (A/E {r['ae_segment']:.2f})" if r["ae_segment"] > 1.15 else
                    f"сегмент {r['segment']} в целом переоценён (A/E {r['ae_segment']:.2f})" if r["ae_segment"] < 0.87 else
                    f"сегмент {r['segment']} откалиброван (A/E {r['ae_segment']:.2f}) — ошибка случайная, не систематическая")
        if r["category"].startswith("A"):
            return (f"ожидалось {r['expected_final']:.3f} убытка за {r['Exposure']:.2f} года, произошло {int(r['ClaimNb'])}; "
                    f"P(N≥{int(r['ClaimNb'])}) = {r['p_at_least_observed']:.2%}; {seg_note}")
        if r["category"].startswith("B"):
            return (f"высокий риск по признакам ({r['glm_drivers']}); вероятность обойтись без убытков "
                    f"за {r['Exposure']:.2f} года даже при таком прогнозе {r['p_zero']:.0%}; {seg_note}")
        return (f"сеть ×{r['ratio_cann_glm']:.2f} к формуле ({r['glm_drivers']}); факт {int(r['ClaimNb'])} убытк. "
                f"при ожидании CANN {r['expected_final']:.3f} / GLM {r['expected_glm']:.3f}; {seg_note}")

    ex["hint"] = ex.apply(hint, axis=1)
    return ex.reset_index(drop=True)


# --------------------------------------------------------------------------- интерпретация
def encode_raw(df: pd.DataFrame, prep: Preprocessor) -> np.ndarray:
    """Исходные признаки полиса как числовая матрица (категории — номер в словаре)."""
    X = np.empty((len(df), len(RAW)))
    for j, c in enumerate(RAW):
        if c in CAT_FEATURES:
            index = {v: i for i, v in enumerate(prep.cat_vocab[c])}
            X[:, j] = df[c].astype(str).map(index).fillna(0).to_numpy(float)
        else:
            X[:, j] = df[c].to_numpy(float)
    return X


def decode_raw(X: np.ndarray, prep: Preprocessor) -> pd.DataFrame:
    cols = {}
    for j, c in enumerate(RAW):
        if c in CAT_FEATURES:
            cols[c] = np.asarray(prep.cat_vocab[c], dtype=object)[np.rint(X[:, j]).astype(int)]
        else:
            cols[c] = X[:, j]
    return pd.DataFrame(cols)


def shap_values(predictors: dict[str, Predictor], models: list[str], test: pd.DataFrame, prep: Preprocessor,
                n_explain: int, n_background: int, max_evals: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SHAP (Permutation explainer) для log-частоты: вклад каждого признака в логарифм прогноза.

    exp(SHAP) — во сколько раз признак полиса изменяет частоту относительно среднего полиса.
    Один и тот же метод и одни и те же полисы для всех моделей — вклады сравнимы.
    """
    import shap

    X = encode_raw(test, prep)
    bg = X[rng.choice(len(X), n_background, replace=False)]
    idx = rng.choice(len(X), n_explain, replace=False)
    frames = []
    for m in models:
        f = (lambda name: (lambda Z: np.log(predictors[name](decode_raw(Z, prep)))))(m)
        explainer = shap.explainers.Permutation(f, shap.maskers.Independent(bg, max_samples=n_background),
                                                feature_names=RAW)
        sv = explainer(X[idx], max_evals=max_evals, silent=True)
        part = pd.DataFrame(sv.values, columns=RAW)
        part.insert(0, "base_value", np.asarray(sv.base_values, float).reshape(-1))
        part.insert(0, "row", np.arange(n_explain))
        part.insert(0, "model", m)
        frames.append(part)
    data = test.iloc[idx][["IDpol", *RAW]].reset_index(drop=True)
    data.insert(0, "row", np.arange(n_explain))
    return pd.concat(frames, ignore_index=True), data


def permutation_importance(predictors: dict[str, Predictor], models: list[str], test: pd.DataFrame,
                           freqs: dict[str, np.ndarray], repeats: int, rng: np.random.Generator) -> pd.DataFrame:
    """Рост девиации на test, если перемешать значения одного признака между полисами."""
    y, e = test["ClaimNb"].to_numpy(float), test["Exposure"].to_numpy()
    base = {m: poisson_deviance(y, freqs[m] * e) for m in models}
    rows = []
    for feat in RAW:
        for r in range(repeats):
            shuffled = test.copy()
            shuffled[feat] = rng.permutation(test[feat].to_numpy())
            for m in models:
                dev = poisson_deviance(y, predictors[m](shuffled) * e)
                rows.append({"feature": feat, "repeat": r, "model": m, "deviance_increase": dev - base[m],
                             "relative_increase": (dev - base[m]) / base[m]})
    out = pd.DataFrame(rows)
    return out.groupby(["feature", "model"], as_index=False)[["deviance_increase", "relative_increase"]].mean()


PDP_GRIDS = {
    "BonusMalus": np.arange(50, 151, 5),
    "DrivAge": np.arange(18, 91, 2),
    "VehAge": np.arange(0, 21, 1),
    "VehPower": np.arange(4, 16, 1),
    "Density": np.unique(np.round(np.geomspace(10, 20000, 15))),
}
PDP_BM_LEVELS = [50, 75, 100, 125]


def partial_dependence(predictors: dict[str, Predictor], models: list[str], sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Средний прогноз частоты при подстановке значения признака всем полисам выборки.

    Второй результат — зависимость от возраста при разных уровнях бонус-малуса: у GLM кривые
    в логарифмической шкале параллельны (эффекты перемножаются), у CANN и CatBoost — нет.
    """
    n = len(sample)
    rows, inter = [], []
    for feat, grid in PDP_GRIDS.items():
        big = pd.concat([sample.assign(**{feat: v}) for v in grid], ignore_index=True)
        for m in models:
            pred = predictors[m](big).reshape(len(grid), n).mean(axis=1)
            rows += [{"feature": feat, "value": float(v), "model": m, "freq_mean": float(p)} for v, p in zip(grid, pred)]
    grid = PDP_GRIDS["DrivAge"]
    for bm in PDP_BM_LEVELS:
        big = pd.concat([sample.assign(BonusMalus=bm, DrivAge=v) for v in grid], ignore_index=True)
        for m in models:
            pred = predictors[m](big).reshape(len(grid), n).mean(axis=1)
            inter += [{"BonusMalus": bm, "DrivAge": float(v), "model": m, "freq_mean": float(p)} for v, p in zip(grid, pred)]
    return pd.DataFrame(rows), pd.DataFrame(inter)


# --------------------------------------------------------------------------- тяжесть и премия
SEVERITY_MODELS = ("credibility", "constant", "glm")
FULL_CREDIBILITY_K = 1082   # ±5 % с вероятностью 90 % (классический стандарт полной достоверности)


def credibility_severity(train: pd.DataFrame, cap: float, loading: float,
                         k: float = FULL_CREDIBILITY_K) -> tuple[pd.DataFrame, dict[str, float]]:
    """Средний убыток по возрастным группам с поправкой на достоверность (limited fluctuation credibility).

    Средний убыток группы смешивается со средним по портфелю: cred = Z·mean_группы + (1 − Z)·mean_портфеля,
    Z = min(1, sqrt(n / n_full)), n — число убытков группы, n_full = k · CV² (CV — коэффициент вариации
    размера убытка). Чем меньше убытков в группе, тем сильнее её оценка притягивается к среднему.
    Считается только по train, на обрезанных суммах; итог умножается на поправку за крупные убытки.
    """
    part, y, w = severity_data(train)
    yc = np.minimum(y, cap)
    overall = float((w * yc).sum() / w.sum())
    cv2 = float(np.average((yc - overall) ** 2, weights=w) / overall ** 2)
    n_full = k * cv2
    g = pd.DataFrame({"DrivAgeG": base_features(part)["DrivAgeG"].to_numpy(), "n": w, "amount": w * yc})
    g = g.groupby("DrivAgeG").sum()
    g["mean_capped"] = g["amount"] / g["n"]
    g["Z"] = np.minimum(1.0, np.sqrt(g["n"] / n_full))
    g["cred_capped"] = g["Z"] * g["mean_capped"] + (1 - g["Z"]) * overall
    g["factor"] = g["cred_capped"] / overall
    g["mean_claim"] = g["cred_capped"] * loading
    return g.drop(columns="amount").reset_index(), {"overall_capped": overall, "cv2": cv2, "n_full": n_full}


def severity_tables(df: pd.DataFrame, train: pd.DataFrame, prep: Preprocessor, models_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сравнение моделей среднего убытка на выборке df: среднее по train, достоверность, GLM Гамма.

    Возвращает метрики и таблицу по возрастным группам (факт и прогноз каждой модели).
    """
    with open(models_dir / "glm_sev.json", encoding="utf-8") as f:
        sev_json = json.load(f)
    params = pd.Series(sev_json["params"], index=sev_json["columns"])
    cap, loading = sev_json["cap"], sev_json["large_loss_loading"]
    part, y_sev, w_sev = severity_data(df)
    pred_glm = glm_predict(params, prep.glm_matrix(part, GLM_SEV_CATS, GLM_SEV_CONT)) * loading
    _, tr_y, tr_w = severity_data(train)
    sev_const = float((tr_w * tr_y).sum() / tr_w.sum())
    cred, _ = credibility_severity(train, cap, loading)
    cred_map = cred.set_index("DrivAgeG")["mean_claim"]
    age = base_features(part)["DrivAgeG"].to_numpy()
    pred_cred = pd.Series(age).map(cred_map).fillna(sev_const).to_numpy()
    severity = pd.DataFrame([
        {"model": "constant_mean", **severity_report(y_sev, np.full(len(y_sev), sev_const), w_sev, cap, loading)},
        {"model": "credibility_age", **severity_report(y_sev, pred_cred, w_sev, cap, loading)},
        {"model": "glm_gamma", **severity_report(y_sev, pred_glm, w_sev, cap, loading)},
    ])
    g = pd.DataFrame({"DrivAgeG": age, "n": w_sev, "amount": y_sev * w_sev,
                      "amount_capped": np.minimum(y_sev, cap) * w_sev, "pred": pred_glm * w_sev})
    g = g.groupby("DrivAgeG").sum()
    sev_age = pd.DataFrame({"claims": g["n"], "observed_mean": g["amount"] / g["n"],
                            "observed_mean_capped": g["amount_capped"] / g["n"],
                            "predicted_mean_glm": g["pred"] / g["n"]}).reset_index()
    sev_age["predicted_mean_constant"] = sev_const
    sev_age["predicted_mean_credibility"] = sev_age["DrivAgeG"].map(cred_map).to_numpy()
    sev_age = sev_age.merge(cred[["DrivAgeG", "n", "Z", "factor"]].rename(columns={"n": "train_claims"}), on="DrivAgeG")
    return severity, sev_age


def severity_and_premium(test: pd.DataFrame, train: pd.DataFrame, prep: Preprocessor, freqs: dict[str, np.ndarray],
                         seg: pd.DataFrame, models_dir: Path, severity_model: str = "constant") -> dict[str, pd.DataFrame]:
    """Размер убытка и чистая премия.

    severity_model — модель среднего убытка в итоговом тарифе:
        credibility — средний убыток возрастной группы, сглаженный к среднему по достоверности;
        constant    — средний убыток по train (одинаковый для всех полисов);
        glm         — GLM Гамма по возрастной группе водителя.
    На validation (этап 2) GLM не превзошёл среднее: множители по возрасту, оценённые по малому
    числу убытков, нестабильны. Поэтому в тарифе — credibility; остальные варианты для сравнения.
    """
    if severity_model not in SEVERITY_MODELS:
        raise ValueError(f"severity_model должен быть одним из {SEVERITY_MODELS}")
    with open(models_dir / "glm_sev.json", encoding="utf-8") as f:
        sev_json = json.load(f)
    params = pd.Series(sev_json["params"], index=sev_json["columns"])
    cap, loading = sev_json["cap"], sev_json["large_loss_loading"]

    severity, sev_age = severity_tables(test, train, prep, models_dir)
    _, tr_y, tr_w = severity_data(train)
    sev_const = float((tr_w * tr_y).sum() / tr_w.sum())
    cred, cred_info = credibility_severity(train, cap, loading)
    cred_map = cred.set_index("DrivAgeG")["mean_claim"]

    # чистая премия = частота × средний убыток
    e = test["Exposure"].to_numpy()
    nsev = test["NSev"].to_numpy(float)
    amount = test["ClaimAmount"].to_numpy(float)
    amount_capped = np.where(nsev > 0, np.minimum(amount / np.maximum(nsev, 1), cap) * nsev, 0.0)
    sev_rates = {"glm": glm_predict(params, prep.glm_matrix(test, GLM_SEV_CATS, GLM_SEV_CONT)) * loading,
                 "constant": np.full(len(test), sev_const),
                 "credibility": base_features(test)["DrivAgeG"].map(cred_map).fillna(sev_const).to_numpy()}
    sev_rate = sev_rates[severity_model]
    rows, deciles, groups = [], {}, []
    for m, f in freqs.items():
        rate = f * sev_rate                  # € в год
        cost = rate * e                      # ожидаемые выплаты за срок полиса
        rows.append({
            "model": m, "premium_mean": float(cost.sum() / e.sum()),
            "premium_p05": float(np.quantile(rate, 0.05)), "premium_median": float(np.median(rate)),
            "premium_p95": float(np.quantile(rate, 0.95)),
            "expected_total": float(cost.sum()), "actual_total": float(amount.sum()),
            "ae_amount": float(amount.sum() / cost.sum()),
            "ae_amount_capped": float(amount_capped.sum() / (cost.sum() / loading)),
            "gini_amount_capped": gini(amount_capped, rate, e),
        })
        if m in ("E1_glm_poisson", FINAL):
            deciles[m] = calibration_table(amount_capped, cost / loading, e).rename(columns={
                "observed": "amount_observed", "predicted": "amount_predicted",
                "freq_observed": "per_year_observed", "freq_predicted": "per_year_predicted"})
        if m in KEY_MODELS:
            for sev_name, sr in sev_rates.items():
                for var in FAIRNESS_VARS:
                    g = pd.DataFrame({"level": seg[var].to_numpy(), "e": e, "cost": f * sr * e, "amount": amount_capped})
                    g = g.groupby("level").sum()
                    groups += [{"variable": var, "level": lvl, "model": m, "severity": sev_name, "exposure": r["e"],
                                "premium_mean": r["cost"] / r["e"],
                                "observed_per_year_capped": r["amount"] / r["e"] * loading}
                               for lvl, r in g.iterrows()]
    with open(models_dir / "severity.json", "w", encoding="utf-8") as fh:
        json.dump({"model": severity_model, "mean_claim": sev_const, "cap": cap, "large_loss_loading": loading,
                   "credibility": {"by_age": cred_map.to_dict(), "k": FULL_CREDIBILITY_K, **cred_info},
                   "glm_alternative": "glm_sev.json"}, fh, ensure_ascii=False, indent=2)
    return {"severity": severity, "severity_by_age": sev_age, "premium": pd.DataFrame(rows),
            "premium_deciles": pd.concat(deciles, names=["model"]), "premium_groups": pd.DataFrame(groups)}


# --------------------------------------------------------------------------- пайплайн
def save_val_severity(df: pd.DataFrame, train: pd.DataFrame, prep: Preprocessor, models_dir: Path, reports_dir: Path) -> None:
    """Сравнение моделей среднего убытка на validation (обоснование выбора модели размера)."""
    severity, sev_age = severity_tables(df[df["split"] == "val"], train, prep, models_dir)
    severity.to_csv(reports_dir / "val_severity.csv", index=False)
    sev_age.to_csv(reports_dir / "val_severity_by_age.csv", index=False)


def run_premium(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Только размер убытка и чистая премия (без bootstrap, SHAP и прочего)."""
    df, _ = load_processed(load_config(cfg["data_config"]))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"].reset_index(drop=True)
    models_dir, reports_dir = resolve(cfg["models_dir"]), resolve(cfg["reports_dir"])
    prep = Preprocessor.load(models_dir / "preprocessor.json")
    predictors, _ = load_models(models_dir, reports_dir, prep, train)
    freqs = {m: f(test) for m, f in predictors.items()}
    prem = severity_and_premium(test, train, prep, freqs, segment_frame(test), models_dir, cfg["severity_model"])
    for name, table in prem.items():
        table.to_csv(reports_dir / f"test_{name}.csv", index=(name == "premium_deciles"))
    save_val_severity(df, train, prep, models_dir, reports_dir)
    print(prem["premium"].to_string(index=False))
    return prem


def run_evaluation(cfg: dict[str, Any]) -> dict[str, Any]:
    t_start = time.perf_counter()
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    timings = {}

    df, _ = load_processed(load_config(cfg["data_config"]))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"].reset_index(drop=True)
    models_dir, reports_dir = resolve(cfg["models_dir"]), resolve(cfg["reports_dir"])
    pred_dir = reports_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    prep = Preprocessor.load(models_dir / "preprocessor.json")
    predictors, info = load_models(models_dir, reports_dir, prep, train)
    y, e = test["ClaimNb"].to_numpy(float), test["Exposure"].to_numpy()
    mu_null = np.full(len(test), info["freq_const"]) * e
    print(f"test: {len(test)} полисов; модели: {', '.join(predictors)}")

    # 1. метрики
    t0 = time.perf_counter()
    freqs = {m: f(test) for m, f in predictors.items()}
    timings["predict_test"] = time.perf_counter() - t0
    member_freqs = {m: f(test) for m, f in info["members"].items()}
    rows = [{"model": m, "label": LABELS.get(m, m), **frequency_report(y, f * e, e, mu_null),
             "n_params": info["n_params"].get(m)} for m, f in {**freqs, **member_freqs}.items()]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(reports_dir / "test_metrics.csv", index=False)

    t0 = time.perf_counter()
    boot = bootstrap_metrics(y, e, freqs, mu_null, group_ids(test), cfg["bootstrap"]["n"], rng)
    boot.to_csv(reports_dir / "test_bootstrap.csv", index=False)
    timings["bootstrap"] = time.perf_counter() - t0
    print(metrics[["model", "poisson_deviance", "d2", "gini", "ae_ratio"]].to_string(index=False))

    # 2. калибровка
    calib = {m: calibration_table(y, f * e, e) for m, f in freqs.items() if m != "E0_constant"}
    pd.concat(calib, names=["model"]).to_csv(reports_dir / "test_calibration.csv")
    pd.DataFrame({"IDpol": test["IDpol"], "ClaimNb": y, "Exposure": e, "ClaimAmount": test["ClaimAmount"],
                  **{f"freq_{m}": f for m, f in freqs.items()}}).to_parquet(pred_dir / "test_predictions.parquet", index=False)

    # 3. ошибки и сегменты
    seg = segment_frame(test)
    density_ref = float(train["Density"].clip(lower=1).median())
    errors = error_examples(test, freqs[FINAL], freqs["E1_glm_poisson"], seg, prep, info["glm_params"], density_ref,
                            **cfg["errors"])
    errors.to_csv(reports_dir / "test_errors.csv", index=False)
    key_mus = {m: freqs[m] * e for m in KEY_MODELS}
    segments = pd.concat([segment_table(seg, y, e, key_mus, v) for v in SEGMENT_VARS], ignore_index=True)
    segments.to_csv(reports_dir / "test_segments.csv", index=False)
    cross = pd.DataFrame({"age": seg["DrivAgeG"].to_numpy(), "bm": seg["BMband"].to_numpy(), "y": y, "e": e,
                          **{f"mu_{m}": v for m, v in key_mus.items()}}).groupby(["age", "bm"]).sum().reset_index()
    for m in KEY_MODELS:
        cross[f"ae_{m}"] = cross["y"] / cross[f"mu_{m}"]
    cross.to_csv(reports_dir / "test_segments_age_bm.csv", index=False)

    # 5. справедливость
    t0 = time.perf_counter()
    fairness = fairness_summary(segments[segments["variable"].isin(FAIRNESS_VARS)])
    fairness.to_csv(reports_dir / "test_fairness.csv", index=False)
    unaware, unaware_groups = unaware_experiment(prep, train, test, seg, mu_null)
    unaware.to_csv(reports_dir / "test_fairness_unaware.csv", index=False)
    unaware_groups.to_csv(reports_dir / "test_fairness_unaware_groups.csv", index=False)
    timings["fairness"] = time.perf_counter() - t0

    # 6. тяжесть и чистая премия
    prem = severity_and_premium(test, train, prep, freqs, seg, models_dir, cfg["severity_model"])
    for name, table in prem.items():
        table.to_csv(reports_dir / f"test_{name}.csv", index=(name == "premium_deciles"))
    save_val_severity(df, train, prep, models_dir, reports_dir)

    # 4. интерпретация
    t0 = time.perf_counter()
    sample = test.sample(cfg["pdp"]["n_rows"], random_state=cfg["seed"])[RAW].reset_index(drop=True)
    pdp, pdp_inter = partial_dependence(predictors, KEY_MODELS, sample)
    pdp.to_csv(reports_dir / "test_pdp.csv", index=False)
    pdp_inter.to_csv(reports_dir / "test_pdp_interaction.csv", index=False)
    timings["pdp"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    perm = permutation_importance(predictors, KEY_MODELS, test, freqs, cfg["permutation"]["repeats"], rng)
    perm.to_csv(reports_dir / "test_permutation_importance.csv", index=False)
    timings["permutation"] = time.perf_counter() - t0

    shap_info = {"computed": False}
    if cfg["shap"]["enabled"]:
        t0 = time.perf_counter()
        sv, sv_data = shap_values(predictors, KEY_MODELS, test, prep, cfg["shap"]["n_explain"],
                                  cfg["shap"]["n_background"], cfg["shap"]["max_evals"], rng)
        sv.to_csv(reports_dir / "test_shap_values.csv", index=False)
        sv_data.to_csv(reports_dir / "test_shap_data.csv", index=False)
        imp = sv.groupby("model")[RAW].apply(lambda g: g.abs().mean()).reset_index() \
            .melt(id_vars="model", var_name="feature", value_name="mean_abs_shap")
        imp.to_csv(reports_dir / "test_shap_importance.csv", index=False)
        timings["shap"] = time.perf_counter() - t0
        shap_info = {"computed": True, **{k: cfg["shap"][k] for k in ("n_explain", "n_background", "max_evals")}}

    timings["total"] = time.perf_counter() - t_start
    run = {
        "config": cfg, "env": env_info(), "test_rows": len(test), "test_claims": int(y.sum()),
        "test_exposure": float(e.sum()), "freq_const_train": info["freq_const"],
        "final_model": {k: info["selection"][k] for k in ("type", "experiment", "seeds", "val_metrics")},
        "e2_experiment": info["e2_experiment"], "models": list(predictors), "shap": shap_info,
        "timings_sec": {k: round(v, 1) for k, v in timings.items()},
    }
    with open(reports_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=2, default=str)
    print(f"Готово за {timings['total']:.0f} с")
    return {"metrics": metrics, "bootstrap": boot, "calibration": calib, "errors": errors, "segments": segments,
            "fairness": fairness, "unaware": unaware, "unaware_groups": unaware_groups, **prem,
            "pdp": pdp, "pdp_interaction": pdp_inter, "permutation": perm, "run": run}


def main() -> None:
    parser = argparse.ArgumentParser(description="Итоговая оценка моделей на test")
    parser.add_argument("--config", default="configs/evaluate.yaml")
    parser.add_argument("--only", choices=["premium"], help="пересчитать только размер убытка и премию")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_premium(cfg) if args.only == "premium" else run_evaluation(cfg)


if __name__ == "__main__":
    main()
