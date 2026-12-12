import numpy as np
import pandas as pd
import pytest

from src.evaluate import bootstrap_metrics, decode_raw, deviance_terms, encode_raw, poisson_ae_ci
from src.features import Preprocessor
from src.metrics import gini, poisson_deviance


def _policies(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "VehPower": rng.integers(4, 12, n), "VehAge": rng.integers(0, 20, n), "DrivAge": rng.integers(18, 80, n),
        "BonusMalus": rng.integers(50, 150, n), "Density": rng.integers(1, 5000, n),
        "Area": rng.choice(list("ABCDEF"), n), "VehBrand": rng.choice(["B1", "B2", "B12"], n),
        "VehGas": rng.choice(["Diesel", "Regular"], n), "Region": rng.choice(["R11", "R24", "R82"], n),
        "Exposure": rng.uniform(0.1, 1.0, n), "ClaimNb": rng.poisson(0.07, n),
    })


def test_weighted_gini_equals_duplicated_rows():
    rng = np.random.default_rng(0)
    n = 3000
    e, f = rng.uniform(0.1, 1, n), rng.uniform(0.02, 0.3, n)
    y = rng.poisson(f * e).astype(float)
    w = rng.integers(0, 3, n).astype(float)
    rep = np.repeat(np.arange(n), w.astype(int))
    assert gini(y, f, e, weights=w) == pytest.approx(gini(y[rep], f[rep], e[rep]), abs=1e-12)
    assert gini(y, f, e, weights=np.ones(n)) == pytest.approx(gini(y, f, e))


def test_deviance_terms_match_metric():
    y = np.array([0.0, 1.0, 2.0, 0.0])
    mu = np.array([0.1, 0.5, 1.5, 0.3])
    assert 2 * deviance_terms(y, mu).mean() == pytest.approx(poisson_deviance(y, mu))


def test_poisson_ae_ci_covers_one_for_exact_prediction():
    lo, hi = poisson_ae_ci(100, 100.0)
    assert lo < 1 < hi
    lo0, hi0 = poisson_ae_ci(0, 5.0)
    assert lo0 == 0 and hi0 > 0


def test_bootstrap_ci_contains_estimate():
    df = _policies(4000)
    y, e = df["ClaimNb"].to_numpy(float), df["Exposure"].to_numpy()
    freqs = {"const": np.full(len(df), 0.07), "E3_cann_final": 0.07 * df["BonusMalus"].to_numpy() / 100}
    groups = pd.Series(np.arange(len(df)) // 2)
    out = bootstrap_metrics(y, e, freqs, freqs["const"] * e, groups, 50, np.random.default_rng(0))
    dev = out[out["metric"] == "poisson_deviance"]
    assert ((dev["ci_low"] <= dev["estimate"] + 1e-9) & (dev["estimate"] <= dev["ci_high"] + 1e-9)).all()
    assert set(out["model"]) == set(freqs)


def test_raw_encoding_roundtrip():
    df = _policies(200)
    prep = Preprocessor().fit(df)
    back = decode_raw(encode_raw(df, prep), prep)
    for c in ["Area", "VehBrand", "VehGas", "Region"]:
        assert (back[c].to_numpy() == df[c].to_numpy()).all()
    assert np.allclose(back["BonusMalus"], df["BonusMalus"])


def test_credibility_shrinks_small_groups():
    from src.evaluate import credibility_severity

    rng = np.random.default_rng(0)
    n = 6000
    df = _policies(n)
    df["DrivAge"] = np.where(np.arange(n) < 60, 19, 45)        # маленькая группа молодых
    df["NSev"] = 1
    df["ClaimAmount"] = rng.gamma(1.0, 1500, n) * np.where(df["DrivAge"] == 19, 2.0, 1.0)
    table, info = credibility_severity(df, cap=1e9, loading=1.0)
    t = table.set_index("DrivAgeG")
    assert 0 < t.loc["18-20", "Z"] < t.loc["41-50", "Z"] <= 1
    young = t.loc["18-20"]
    assert info["overall_capped"] < young["cred_capped"] < young["mean_capped"]
