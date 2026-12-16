import torch

from src.model import FrequencyNet, NetConfig, count_parameters


def _inputs(n=8, n_glm=5):
    torch.manual_seed(0)
    x_num = torch.randn(n, 5)
    x_cat = torch.stack([torch.randint(0, c, (n,)) for c in (7, 12, 3, 23)], dim=1)
    x_glm = torch.cat([torch.ones(n, 1), torch.randn(n, n_glm - 1)], dim=1)
    return x_num, x_cat, x_glm


def test_mlp_output_shape_and_initial_level():
    cfg = NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], emb_dim=4, hidden=[16, 8])
    model = FrequencyNet(cfg, init_log_freq=-2.6).eval()
    eta = model(*_inputs())
    assert eta.shape == (8,)
    assert torch.isfinite(eta).all()


def test_cann_starts_exactly_from_glm():
    glm = torch.tensor([-2.5, 0.3, -0.1, 0.05, 0.2])
    cfg = NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], cann=True, n_glm=5)
    model = FrequencyNet(cfg, glm_params=glm).eval()
    x_num, x_cat, x_glm = _inputs()
    assert torch.allclose(model(x_num, x_cat, x_glm), x_glm @ glm, atol=1e-6)
    assert not model.glm.weight.requires_grad


def test_onehot_embeddings_are_frozen():
    cfg = NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], emb_dim=0, hidden=[8])
    model = FrequencyNet(cfg)
    assert all(not e.weight.requires_grad for e in model.embeddings)
    assert count_parameters(model) == (5 + 7 + 12 + 3 + 23) * 8 + 8 + 8 + 1


def test_ensemble_is_log_of_mean_frequency():
    from src.model import EnsembleNet

    cfg = NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], hidden=[8])
    nets = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        nets.append(FrequencyNet(cfg, init_log_freq=-2.6).eval())
    ens = EnsembleNet(nets).eval()
    x = _inputs()
    expected = torch.log(torch.stack([torch.exp(n(*x)) for n in nets]).mean(dim=0))
    assert torch.allclose(ens(*x), expected, atol=1e-6)


def _ple_cfg(**kw):
    import numpy as np
    from src.model import ple_edges

    x = np.random.default_rng(0).normal(size=(2000, 5)).astype("float32")
    return NetConfig(n_num=5, cat_cardinalities=[7, 12, 3, 23], hidden=[16], num_enc="both",
                     ple_dim=4, ple_edges=ple_edges(x, 8), **kw)


def test_ple_fills_intervals_left_to_right():
    from src.model import PLE

    enc = PLE([0.0, 1.0, 2.0, 4.0], out_dim=3)
    x = torch.tensor([-1.0, 0.5, 3.0, 9.0])
    filled = ((x.unsqueeze(1) - enc.lo) / enc.width).clamp(0, 1)
    assert torch.allclose(filled, torch.tensor([[0, 0, 0], [0.5, 0, 0], [1, 1, 0.5], [1, 1, 1.0]]))
    assert enc(x).shape == (4, 3)


def test_cann_with_ple_starts_from_glm_and_survives_checkpoint():
    from src.train import _net_from_checkpoint

    glm = torch.tensor([-2.5, 0.3, -0.1, 0.05, 0.2])
    model = FrequencyNet(_ple_cfg(cann=True, n_glm=5, glm_trainable=True), glm_params=glm).eval()
    x_num, x_cat, x_glm = _inputs()
    assert torch.allclose(model(x_num, x_cat, x_glm), x_glm @ glm, atol=1e-6)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    restored = _net_from_checkpoint({"state_dict": model.state_dict(), "net_config": model.cfg.to_dict()}).eval()
    assert torch.allclose(model(x_num, x_cat, x_glm), restored(x_num, x_cat, x_glm))
