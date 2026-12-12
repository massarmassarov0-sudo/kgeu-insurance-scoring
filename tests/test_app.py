import math

import pandas as pd

from src.app import error_text, p_at_least, pick_examples, verdict


def test_p_at_least_matches_poisson():
    mu = 0.3
    assert abs(p_at_least(0, mu) - 1.0) < 1e-12
    assert abs(p_at_least(1, mu) - (1 - math.exp(-mu))) < 1e-12
    assert p_at_least(2, mu) < p_at_least(1, mu)


def test_verdict_and_error_text():
    assert "как и ожидалось" in verdict(0, 0.02)
    assert "Редкое событие" in verdict(3, 0.03)
    assert error_text(100, 100) == "почти точно"
    assert error_text(60, 100) == "занизила на 40%"


def test_pick_examples_returns_requested_kinds():
    df = pd.DataFrame({
        "Exposure": [1.0] * 6, "ClaimNb": [1, 0, 1, 0, 1, 0],
        "freq": [0.5, 0.01, 0.2, 0.05, 0.01, 0.6], "correction": [1.0, 1.0, 2.0, 0.5, 1.0, 1.0],
    })
    ex = pick_examples(df, 6, seed=0)
    assert len(ex) >= 4 and all(i in df.index for _, i in ex)
