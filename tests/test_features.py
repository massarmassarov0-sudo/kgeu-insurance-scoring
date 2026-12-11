import numpy as np
import pandas as pd

from src.features import GLM_FREQ_CATS, NN_CAT, NN_NUM, Preprocessor


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "VehPower": rng.integers(4, 16, n), "VehAge": rng.integers(0, 40, n), "DrivAge": rng.integers(18, 100, n),
        "BonusMalus": rng.integers(50, 230, n), "Density": rng.integers(1, 27000, n),
        "Area": rng.choice(list("ABCDEF"), n), "VehBrand": rng.choice(["B1", "B2", "B12"], n),
        "VehGas": rng.choice(["Regular", "Diesel"], n), "Region": rng.choice(["R11", "R24", "R82"], n),
        "Exposure": rng.uniform(0.1, 1, n),
    })


def test_nn_arrays_shapes_and_unknown_category(tmp_path):
    train = _toy()
    prep = Preprocessor().fit(train)
    new = _toy(5, seed=1)
    new.loc[0, "Region"] = "R99"  # нет в train
    x_num, x_cat = prep.nn_arrays(new)
    assert x_num.shape == (5, len(NN_NUM)) and x_num.dtype == np.float32
    assert x_cat.shape == (5, len(NN_CAT)) and x_cat[0, NN_CAT.index("Region")] == 0
    prep.save(tmp_path / "p.json")
    again = Preprocessor.load(tmp_path / "p.json")
    assert np.allclose(again.nn_arrays(new)[0], x_num)


def test_glm_matrix_has_reference_coding():
    train = _toy()
    prep = Preprocessor().fit(train)
    X = prep.glm_matrix(train, GLM_FREQ_CATS)
    assert list(X.columns) == prep.glm_columns(GLM_FREQ_CATS)
    assert (X["const"] == 1).all()
    for col in GLM_FREQ_CATS:
        assert f"{col}={prep.glm_reference[col]}" not in X.columns
