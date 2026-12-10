import numpy as np
import pandas as pd
import pytest

from src.data import FEATURES, clean, group_ids, split_by_groups


def _toy_freq(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "IDpol": np.arange(1, n + 1, dtype=float),
            "ClaimNb": rng.choice([0, 0, 0, 1, 2, 6], size=n).astype(float),
            "Exposure": rng.uniform(0.05, 1.3, size=n),
            "Area": rng.choice(["'A'", "'B'", "'C'"], size=n),
            "VehPower": rng.integers(4, 10, size=n),
            "VehAge": rng.integers(0, 3, size=n),
            "DrivAge": rng.integers(18, 21, size=n),
            "BonusMalus": rng.choice([50, 100], size=n),
            "VehBrand": rng.choice(["B1", "B2"], size=n),
            "VehGas": rng.choice(["'Regular'", "'Diesel'"], size=n),
            "Density": rng.choice([100, 1000], size=n),
            "Region": rng.choice(["R11", "R24"], size=n),
        }
    )


def _toy_sev(freq: pd.DataFrame) -> pd.DataFrame:
    with_claims = freq.loc[freq["ClaimNb"] > 0, "IDpol"].to_numpy()
    paid = with_claims[: len(with_claims) // 2]  # у половины убытков нет суммы
    return pd.DataFrame({"IDpol": np.repeat(paid, 2), "ClaimAmount": 1000.0})


def test_clean_fixes_data_errors():
    freq = _toy_freq()
    df, stats = clean(freq, _toy_sev(freq))
    assert df["ClaimNb"].max() <= 4
    assert df["Exposure"].max() <= 1.0
    assert not ((df["ClaimNb"] > 0) & (df["ClaimAmount"] <= 0)).any()
    assert set(df["Area"]) <= {"A", "B", "C"}
    assert stats["claimnb_above_max"] > 0 and stats["exposure_above_max"] > 0
    assert len(df) == len(freq)


def test_split_keeps_groups_together_and_respects_shares():
    df, _ = clean(_toy_freq(n=5000, seed=1), pd.DataFrame({"IDpol": [], "ClaimAmount": []}))
    split = split_by_groups(df, 0.7, 0.15, 0.15, seed=42)
    groups = group_ids(df)
    assert groups.groupby(split.to_numpy()).apply(set).pipe(
        lambda s: not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"])
    )
    shares = split.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.7, abs=0.1)
    assert set(split.unique()) == {"train", "val", "test"}


def test_split_is_reproducible():
    df, _ = clean(_toy_freq(n=1000), pd.DataFrame({"IDpol": [], "ClaimAmount": []}))
    a = split_by_groups(df, 0.7, 0.15, 0.15, seed=42)
    b = split_by_groups(df, 0.7, 0.15, 0.15, seed=42)
    assert a.equals(b)
    assert len(FEATURES) == 9
