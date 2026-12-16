import numpy as np
import pandas as pd
import pytest
import torch

from src.features import GLM_FREQ_CATS, Preprocessor
from src.inference import FEATURES, PolicyEncoder, validate_policy
from src.model import EnsembleNet, FrequencyNet, NetConfig


def _policies(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "VehPower": rng.integers(4, 16, n), "VehAge": rng.integers(0, 40, n), "DrivAge": rng.integers(18, 100, n),
        "BonusMalus": rng.integers(50, 230, n), "Density": rng.integers(1, 27000, n),
        "Area": rng.choice(list("ABCDEF"), n), "VehBrand": rng.choice(["B1", "B2", "B12", "B14"], n),
        "VehGas": rng.choice(["Diesel", "Regular"], n), "Region": rng.choice(["R11", "R24", "R82", "R93"], n),
        "Exposure": rng.uniform(0.1, 1.0, n), "ClaimNb": rng.poisson(0.07, n),
    })


def _encoder(df: pd.DataFrame) -> tuple[Preprocessor, PolicyEncoder]:
    prep = Preprocessor().fit(df)
    payload = {"nn_num": ["VehPower", "VehAge", "DrivAge", "logBonusMalus", "logDensity"],
               "nn_cat": ["Area", "VehBrand", "VehGas", "Region"],
               "clip": {"VehPower": [4, 12], "VehAge": [0, 20], "DrivAge": [18, 90], "BonusMalus": [50, 150]},
               "num_mean": prep.num_mean, "num_std": prep.num_std, "cat_vocab": prep.cat_vocab}
    return prep, PolicyEncoder(payload, prep.glm_columns(GLM_FREQ_CATS))


def test_numpy_encoder_matches_training_preprocessing():
    df = _policies()
    prep, enc = _encoder(df.iloc[:400])
    test = df.iloc[400:]                      # включая значения вне диапазона обучения
    x = enc.encode(test[FEATURES].to_dict("records"))
    x_num, x_cat = prep.nn_arrays(test)
    x_glm = prep.glm_matrix(test, GLM_FREQ_CATS).to_numpy()
    assert np.allclose(x["x_num"], x_num, atol=1e-6)
    assert (x["x_cat"] == x_cat).all()
    assert np.allclose(x["x_glm"], x_glm)


def test_unknown_category_maps_to_zero():
    df = _policies()
    _, enc = _encoder(df)
    p = dict(df[FEATURES].iloc[0])
    p["Region"] = "R999"
    assert enc.encode([p])["x_cat"][0, 3] == 0


def test_validate_policy_reports_errors():
    good = {"VehPower": 6, "VehAge": 3, "DrivAge": 40, "BonusMalus": 50, "Density": 1000,
            "Area": "C", "VehBrand": "B12", "VehGas": "Diesel", "Region": "R11"}
    assert validate_policy(good) == []
    bad = {**good, "DrivAge": 12, "BonusMalus": "много"}
    del bad["Region"]
    errors = validate_policy(bad)
    assert len(errors) == 3
    vocab = {"Area": ["C"], "VehBrand": ["B12"], "VehGas": ["Diesel"], "Region": ["R11"]}
    assert validate_policy({**good, "Area": "Z"}, vocab)


@pytest.mark.parametrize("num_enc", ["std", "both"])
def test_onnx_export_matches_pytorch(tmp_path, num_enc):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from src.export_onnx import ExportWrapper, export
    from src.model import ple_edges

    torch.manual_seed(0)
    edges = ple_edges(np.random.default_rng(0).normal(size=(2000, 5)), 8) if num_enc != "std" else []
    nets = []
    for _ in range(3):
        cfg = NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], hidden=[16, 8], cann=True, n_glm=6, glm_trainable=True,
                        num_enc=num_enc, ple_dim=4, ple_edges=edges)
        net = FrequencyNet(cfg, glm_params=torch.randn(6) * 0.1)
        torch.nn.init.normal_(net.head.weight, std=0.1)
        nets.append(net.eval())
    model = EnsembleNet(nets).eval()
    path = tmp_path / f"m_{num_enc}.onnx"
    export(ExportWrapper(model), 5, 4, 6, path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for n in (1, 5, 300):                     # динамическая ось batch
        x_num = torch.randn(n, 5)
        x_cat = torch.stack([torch.randint(0, c, (n,)) for c in (7, 12, 3, 23)], dim=1)
        x_glm = torch.randn(n, 6)
        with torch.no_grad():
            ref = model(x_num, x_cat, x_glm).numpy()
        log_freq, freq, members = sess.run(None, {"x_num": x_num.numpy(), "x_cat": x_cat.numpy(), "x_glm": x_glm.numpy()})
        assert log_freq.shape == (n,) and members.shape == (n, 3)
        assert np.abs(log_freq - ref).max() < 1e-4
        assert np.allclose(freq, members.mean(axis=1), rtol=1e-5)
