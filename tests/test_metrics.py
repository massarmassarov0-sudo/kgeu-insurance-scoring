import numpy as np
import pytest

from src.metrics import calibration_table, d2_score, frequency_report, gini, poisson_deviance


def test_poisson_deviance_zero_for_perfect_prediction():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert poisson_deviance(y, y + 1e-12) == pytest.approx(0.0, abs=1e-6)
    assert poisson_deviance(y, np.full(4, y.mean())) > 0


def test_gini_ranks_risk():
    rng = np.random.default_rng(0)
    exposure = np.ones(20000)
    true_freq = rng.uniform(0.01, 0.3, size=20000)
    y = rng.poisson(true_freq)
    assert gini(y, true_freq, exposure) > 0.2
    assert abs(gini(y, rng.uniform(size=20000), exposure)) < 0.05


def test_report_and_calibration_consistent():
    rng = np.random.default_rng(1)
    exposure = rng.uniform(0.1, 1.0, size=5000)
    freq = rng.uniform(0.05, 0.2, size=5000)
    y = rng.poisson(freq * exposure)
    mu_null = np.full(5000, y.sum() / exposure.sum()) * exposure
    rep = frequency_report(y, freq * exposure, exposure, mu_null)
    assert rep["d2"] == pytest.approx(d2_score(y, freq * exposure, mu_null))
    table = calibration_table(y, freq * exposure, exposure)
    assert len(table) == 10
    assert table["observed"].sum() == y.sum()


def test_gini_of_constant_is_zero_regardless_of_row_order():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)  # убытки в начале таблицы
    assert gini(y, np.full(10, 0.07), np.ones(10)) == pytest.approx(0.0)
    exposure = np.linspace(0.1, 1.0, 10)
    mu = np.full(10, 0.07) * exposure
    assert gini(y, mu / exposure, exposure) == pytest.approx(0.0)
