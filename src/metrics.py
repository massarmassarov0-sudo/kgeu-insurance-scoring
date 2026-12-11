"""Метрики для частоты убытков (пуассоновская регрессия с экспозицией).

Обозначения: y — фактическое число убытков полиса, mu — прогноз числа убытков
за срок наблюдения (= прогноз частоты × экспозиция).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Средняя пуассоновская девиация на полис (меньше — лучше)."""
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-12, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)
    return float(2.0 * term.mean())


def d2_score(y: np.ndarray, mu: np.ndarray, mu_null: np.ndarray) -> float:
    """Доля объяснённой девиации относительно константной модели (аналог R²)."""
    return 1.0 - poisson_deviance(y, mu) / poisson_deviance(y, mu_null)


def lorenz_curve(y: np.ndarray, freq_pred: np.ndarray, exposure: np.ndarray,
                 weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Кривая Лоренца: полисы упорядочены по прогнозу частоты от безопасных к рискованным.

    x — накопленная доля экспозиции, y — накопленная доля фактических убытков.
    Полисы с одинаковым прогнозом образуют один отрезок (модель их не различает),
    поэтому результат не зависит от порядка строк в данных; для константы Gini = 0.
    weights — кратность каждого полиса (используется в bootstrap).
    """
    # округление убирает расхождения в последних знаках (mu / exposure * exposure ≠ mu)
    freq_pred = np.round(np.asarray(freq_pred, float), 10)
    order = np.argsort(freq_pred, kind="stable")
    fp = freq_pred[order]
    w = np.ones(len(fp)) if weights is None else np.asarray(weights, float)
    cum_exp = np.cumsum((np.asarray(exposure, float) * w)[order])
    cum_claims = np.cumsum((np.asarray(y, float) * w)[order])
    block_end = np.r_[fp[1:] != fp[:-1], True]
    return (np.r_[0.0, cum_exp[block_end] / cum_exp[-1]],
            np.r_[0.0, cum_claims[block_end] / cum_claims[-1]])


def gini(y: np.ndarray, freq_pred: np.ndarray, exposure: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Коэффициент Джини по кривой Лоренца: способность модели ранжировать риск (больше — лучше)."""
    x, c = lorenz_curve(y, freq_pred, exposure, weights)
    area = float(np.sum((x[1:] - x[:-1]) * (c[1:] + c[:-1]) / 2.0))  # площадь под кривой (трапеции)
    return 1.0 - 2.0 * area


def calibration_table(y: np.ndarray, mu: np.ndarray, exposure: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Сравнение прогноза и факта по группам риска (децили прогнозной частоты)."""
    freq_pred = np.asarray(mu, float) / np.asarray(exposure, float)
    bins = pd.qcut(pd.Series(freq_pred).rank(method="first"), n_bins, labels=False)
    t = pd.DataFrame({"bin": bins, "exposure": exposure, "observed": y, "predicted": mu})
    t = t.groupby("bin").sum()
    t["freq_observed"] = t["observed"] / t["exposure"]
    t["freq_predicted"] = t["predicted"] / t["exposure"]
    t["ae_ratio"] = t["observed"] / t["predicted"]
    return t


def gamma_deviance(y: np.ndarray, mu: np.ndarray, w: np.ndarray | None = None) -> float:
    """Средняя гамма-девиация (для размера убытка; меньше — лучше)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    return float(2.0 * np.average((y - mu) / mu - np.log(y / mu), weights=w))


def frequency_report(y: np.ndarray, mu: np.ndarray, exposure: np.ndarray, mu_null: np.ndarray) -> dict[str, float]:
    """Сводка метрик частоты для таблицы экспериментов."""
    y, mu, exposure = np.asarray(y, float), np.asarray(mu, float), np.asarray(exposure, float)
    return {
        "poisson_deviance": poisson_deviance(y, mu),
        "d2": d2_score(y, mu, mu_null),
        "gini": gini(y, mu / exposure, exposure),
        "mae": float(np.abs(y - mu).mean()),
        "rmse": float(np.sqrt(((y - mu) ** 2).mean())),
        "ae_ratio": float(y.sum() / mu.sum()),
    }
