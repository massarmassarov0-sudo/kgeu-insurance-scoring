"""E5 (песочница): можно ли догнать CatBoost нейросетью. Основной код src/ не меняется.

Все сравнения — только на validation (test не трогаем, пока не выбрано решение).
Ориентиры на validation: формула GLM 0,24161 · итоговая модель (ансамбль 3 CANN) 0,23873 · CatBoost 0,23669.

Группы (запуск из корня репозитория):
    python -m research.e5.e5 --group ensemble   # итоговая CANN × 20 seed: как растёт качество с размером ансамбля
    python -m research.e5.e5 --group reg        # регуляризация и долгое обучение (dropout, weight decay, cosine)
    python -m research.e5.e5 --group ple        # эмбеддинги числовых признаков (piecewise-linear encoding)
    python -m research.e5.e5 --group extra      # вокруг победителя: границы интервалов по дереву, без формулы, формула заморожена
    python -m research.e5.e5 --group optuna     # автоматический подбор (нужен pip install optuna)
    python -m research.e5.e5 --group optuna2 --trials 30   # второй круг вокруг победителя, 2 seed на вариант
    python -m research.e5.e5 --group final      # лучшая найденная конфигурация × 10 seed, ансамбль
    python -m research.e5.e5 --group testcheck  # однократная проверка на test (3 seed, сравнение с текущей CANN и CatBoost)
    python -m research.e5.e5 --report           # только пересобрать сводку и графики

Результаты: research/e5/results/ (runs.csv, summary.csv, ensembles.csv, ensemble_size.csv, curves_*.png).
Прогнозы на validation для ансамблей — results/preds/ (в git не попадают).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import load_config, set_seed
from src.metrics import frequency_report, poisson_deviance
from src.train import Split, prepare_data

OUT = Path(__file__).resolve().parent / "results"
PRED = OUT / "preds"
REF = {"GLM": 0.24161, "итог (3 CANN)": 0.23873, "CatBoost": 0.23669}


# --------------------------------------------------------------------------- конфигурация

@dataclass
class Spec:
    name: str
    hidden: list[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.0
    emb_dim: int = 4
    num_enc: str = "std"          # std — как сейчас; ple — интервальные эмбеддинги; both — оба
    ple_bins: int = 16
    ple_dim: int = 8
    ple_mode: str = "quantile"    # quantile — интервалы поровну полисов; tree — границы ставит дерево там, где меняется риск
    cann: bool = True             # False — обычная MLP с PLE, без формулы
    glm_trainable: bool = True
    lr: float = 0.002
    weight_decay: float = 1e-5
    batch_size: int = 2048
    sched: str = "plateau"        # plateau — как сейчас; cosine — плавное снижение шага
    max_epochs: int = 60
    patience: int = 6

    def short(self) -> str:
        d = asdict(Spec(name=""))
        diff = {k: v for k, v in asdict(self).items() if k != "name" and v != d[k]}
        return ", ".join(f"{k}={v}" for k, v in diff.items()) or "как итоговая CANN"


BASE = Spec("cann_trainable")      # = E3_cann_glm_trainable

GROUPS: dict[str, tuple[list[Spec], list[int]]] = {
    "ensemble": ([BASE], list(range(42, 62))),
    "reg": ([
        replace(BASE, name="reg_dropout01", dropout=0.1),
        replace(BASE, name="reg_dropout02_wd1e-4", dropout=0.2, weight_decay=1e-4),
        replace(BASE, name="reg_wide_dropout02", hidden=[128, 64], dropout=0.2, weight_decay=1e-4),
        replace(BASE, name="reg_cosine_lr1e-3", lr=1e-3, sched="cosine", max_epochs=40, patience=10,
                dropout=0.1, weight_decay=1e-4),
    ], [42, 43, 44]),
    "ple": ([
        replace(BASE, name="ple16", num_enc="ple", ple_bins=16),
        replace(BASE, name="ple32", num_enc="ple", ple_bins=32),
        replace(BASE, name="ple16_dropout01", num_enc="ple", ple_bins=16, dropout=0.1, weight_decay=1e-4),
        replace(BASE, name="both16_dropout01", num_enc="both", ple_bins=16, dropout=0.1, weight_decay=1e-4),
    ], [42, 43, 44]),
}

# победитель первого круга Optuna и проверки вокруг него
WIN = replace(BASE, name="win", hidden=[64], dropout=0.29, num_enc="ple", ple_bins=32, lr=1.05e-3,
              weight_decay=4e-5, max_epochs=60, patience=8)
GROUPS["extra"] = ([
    replace(WIN, name="win_tree32", ple_mode="tree"),            # границы интервалов по риску, а не поровну
    replace(WIN, name="win_tree64", ple_mode="tree", ple_bins=64),
    replace(WIN, name="win_mlp", cann=False),                    # нужна ли формула, если есть PLE
    replace(WIN, name="win_glm_frozen", glm_trainable=False),    # формула заморожена
], [42, 43, 44])


# --------------------------------------------------------------------------- модель

class PLE(nn.Module):
    """Piecewise-linear encoding числового признака: значение → доли заполнения интервалов (0…1)."""

    def __init__(self, edges: np.ndarray, out_dim: int):
        super().__init__()
        e = torch.tensor(edges, dtype=torch.float32)
        self.register_buffer("lo", e[:-1])
        self.register_buffer("width", (e[1:] - e[:-1]).clamp_min(1e-6))
        self.proj = nn.Sequential(nn.Linear(len(edges) - 1, out_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # x: [batch]
        return self.proj(((x[:, None] - self.lo) / self.width).clamp(0, 1))


class E5Net(nn.Module):
    """CANN: η = формула GLM + MLP-поправка (выход поправки обнулён — старт ровно с формулы)."""

    def __init__(self, spec: Spec, cards: list[int], glm_params: torch.Tensor, num_edges: list[np.ndarray],
                 init_log_freq: float = 0.0):
        super().__init__()
        self.spec = spec
        self.embeddings = nn.ModuleList()
        width = 0
        for card in cards:
            dim = max(1, min(spec.emb_dim, card - 1))
            self.embeddings.append(nn.Embedding(card, dim))
            width += dim
        self.ple = nn.ModuleList([PLE(e, spec.ple_dim) for e in num_edges]) if spec.num_enc in ("ple", "both") else None
        n_num = len(num_edges)
        width += (n_num if spec.num_enc in ("std", "both") else 0) + (n_num * spec.ple_dim if self.ple else 0)
        layers: list[nn.Module] = []
        for h in spec.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            if spec.dropout > 0:
                layers.append(nn.Dropout(spec.dropout))
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)
        if spec.cann:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.glm = nn.Linear(len(glm_params), 1, bias=False)
            self.glm.weight.data.copy_(glm_params.view(1, -1))
            self.glm.weight.requires_grad_(spec.glm_trainable)
        else:
            self.glm = None
            nn.init.constant_(self.head.bias, init_log_freq)

    def forward(self, x_num, x_cat, x_glm):
        parts = [x_num] if self.spec.num_enc in ("std", "both") else []
        parts += [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        if self.ple is not None:
            parts += [m(x_num[:, j]) for j, m in enumerate(self.ple)]
        eta = self.head(self.body(torch.cat(parts, dim=1))).squeeze(-1)
        return eta + self.glm(x_glm).squeeze(-1) if self.glm is not None else eta


def ple_edges(train: Split, bins: int, mode: str = "quantile") -> list[np.ndarray]:
    x = train.x_num.cpu().numpy()
    if mode == "quantile":
        return [np.unique(np.quantile(x[:, j], np.linspace(0, 1, bins + 1))) for j in range(x.shape[1])]
    from sklearn.tree import DecisionTreeRegressor
    freq, w = train.y_np / train.exposure, train.exposure
    edges = []
    for j in range(x.shape[1]):
        tree = DecisionTreeRegressor(criterion="poisson", max_leaf_nodes=bins, min_samples_leaf=2000, random_state=0)
        tree.fit(x[:, j:j + 1], freq, sample_weight=w)
        cuts = tree.tree_.threshold[tree.tree_.feature >= 0]
        edges.append(np.unique(np.concatenate([[x[:, j].min()], cuts, [x[:, j].max()]])))
    return edges


# --------------------------------------------------------------------------- обучение

@torch.no_grad()
def predict(model: nn.Module, s: Split, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = [torch.exp(model(s.x_num[i:i + batch], s.x_cat[i:i + batch], s.x_glm[i:i + batch])).cpu()
           for i in range(0, len(s), batch)]
    return torch.cat(out).numpy().astype(float)


def fit(spec: Spec, seed: int, data: dict, device: torch.device):
    set_seed(seed)
    train, val = data["train"], data["val"]
    model = E5Net(spec, data["prep"].cat_cardinalities(), data["glm_params"],
                  ple_edges(train, spec.ple_bins, spec.ple_mode), float(np.log(data["freq_const"]))).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=spec.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.max_epochs) if spec.sched == "cosine"
             else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2))
    loss_fn = nn.PoissonNLLLoss(log_input=True, full=False)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, wait, hist = np.inf, None, 0, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, spec.max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(train), generator=gen).to(device).split(spec.batch_size):
            loss = loss_fn(model(train.x_num[idx], train.x_cat[idx], train.x_glm[idx]) + train.log_e[idx], train.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dev_tr = poisson_deviance(train.y_np, predict(model, train) * train.exposure)
        dev_va = poisson_deviance(val.y_np, predict(model, val) * val.exposure)
        hist.append({"epoch": epoch, "train_deviance": dev_tr, "val_deviance": dev_va, "lr": opt.param_groups[0]["lr"]})
        sched.step() if spec.sched == "cosine" else sched.step(dev_va)
        if dev_va < best - 1e-6:
            best, best_epoch, wait, best_state = dev_va, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if epoch == 1 or epoch % 5 == 0 or wait >= spec.patience:
            print(f"  {spec.name} seed={seed} эпоха {epoch:2d}: train {dev_tr:.5f}  val {dev_va:.5f}")
        if wait >= spec.patience:
            break
    model.load_state_dict(best_state)
    h = pd.DataFrame(hist)
    info = {"best_epoch": best_epoch, "epochs_run": epoch, "fit_seconds": round(time.perf_counter() - t0, 1),
            "n_params": sum(p.numel() for p in params),
            "train_dev_at_best": float(h.loc[h["epoch"] == best_epoch, "train_deviance"].iloc[0])}
    return model, h, info


# --------------------------------------------------------------------------- запуск и отчёт

def run(specs: list[Spec], seeds: list[int], data: dict, device: torch.device) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    (OUT / "history").mkdir(exist_ok=True)
    val = data["val"]
    mu_null = data["freq_const"] * val.exposure
    runs_path = OUT / "runs.csv"
    for spec in specs:
        for seed in seeds:
            model, hist, info = fit(spec, seed, data, device)
            freq = predict(model, val)
            np.save(PRED / f"{spec.name}_seed{seed}.npy", freq.astype(np.float32))
            hist.to_csv(OUT / "history" / f"{spec.name}_seed{seed}.csv", index=False)
            row = {"experiment": spec.name, "seed": seed, "spec": spec.short(),
                   **frequency_report(val.y_np, freq * val.exposure, val.exposure, mu_null), **info}
            row["gap_train_val"] = row["poisson_deviance"] - row["train_dev_at_best"]
            old = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
            if len(old):
                old = old[~((old["experiment"] == spec.name) & (old["seed"] == seed))]
            pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(runs_path, index=False)
            (OUT / "specs").mkdir(exist_ok=True)
            (OUT / "specs" / f"{spec.name}.json").write_text(json.dumps(asdict(spec), ensure_ascii=False, indent=2))
            print(f"→ {spec.name} seed {seed}: val {row['poisson_deviance']:.5f} (D² {row['d2']:.4f}), "
                  f"train {info['train_dev_at_best']:.5f}, эпоха {info['best_epoch']}/{info['epochs_run']}, "
                  f"{info['fit_seconds']} с")


def report(data: dict) -> None:
    runs = pd.read_csv(OUT / "runs.csv")
    val = data["val"]
    mu_null = data["freq_const"] * val.exposure
    summ = runs.groupby("experiment", sort=False).agg(
        spec=("spec", "first"), n_seeds=("seed", "count"), deviance_mean=("poisson_deviance", "mean"),
        deviance_std=("poisson_deviance", "std"), d2_mean=("d2", "mean"), gini_mean=("gini", "mean"),
        gap_mean=("gap_train_val", "mean"), best_epoch_mean=("best_epoch", "mean"),
        seconds_mean=("fit_seconds", "mean"), n_params=("n_params", "first")).reset_index()
    ens_rows, size_rows = [], []
    for name, part in runs.groupby("experiment", sort=False):
        seeds = sorted(part["seed"])
        preds = [np.load(PRED / f"{name}_seed{s}.npy").astype(float) for s in seeds if (PRED / f"{name}_seed{s}.npy").exists()]
        if len(preds) >= 2:
            r = frequency_report(val.y_np, np.mean(preds, axis=0) * val.exposure, val.exposure, mu_null)
            ens_rows.append({"experiment": name, "n_members": len(preds), **r})
        if len(preds) >= 10:
            for k in (1, 3, 5, 10, 15, 20):
                if k <= len(preds):
                    r = frequency_report(val.y_np, np.mean(preds[:k], axis=0) * val.exposure, val.exposure, mu_null)
                    size_rows.append({"experiment": name, "k": k, **r})
    ens = pd.DataFrame(ens_rows)
    summ = summ.merge(ens[["experiment", "poisson_deviance", "d2"]].rename(
        columns={"poisson_deviance": "ensemble_deviance", "d2": "ensemble_d2"}), on="experiment", how="left")
    summ = summ.sort_values("ensemble_deviance").reset_index(drop=True)
    summ.to_csv(OUT / "summary.csv", index=False)
    ens.to_csv(OUT / "ensembles.csv", index=False)
    if size_rows:
        pd.DataFrame(size_rows).to_csv(OUT / "ensemble_size.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nОриентиры (validation):", ", ".join(f"{k} {v:.5f}" for k, v in REF.items()))
    print(summ[["experiment", "n_seeds", "deviance_mean", "deviance_std", "ensemble_deviance", "ensemble_d2",
                "gap_mean", "best_epoch_mean"]].round(5).to_string(index=False))
    if size_rows:
        print("\nРазмер ансамбля:")
        print(pd.DataFrame(size_rows)[["experiment", "k", "poisson_deviance", "d2"]].round(5).to_string(index=False))
    plot_curves(summ["experiment"].tolist())


def plot_curves(names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in names if (OUT / "history" / f"{n}_seed42.csv").exists()]
    if not names:
        return
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
    for ax, name in zip(axes.flat, names):
        h = pd.read_csv(OUT / "history" / f"{name}_seed42.csv")
        ax.plot(h["epoch"], h["train_deviance"], label="train")
        ax.plot(h["epoch"], h["val_deviance"], label="validation")
        ax.axvline(h.loc[h["val_deviance"].idxmin(), "epoch"], color="grey", ls=":")
        ax.axhline(REF["CatBoost"], color="#27ae60", ls="--", lw=1, label="CatBoost (val)")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("эпоха")
        ax.set_ylabel("девиация")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=130)
    plt.close(fig)


def run_optuna(data: dict, device: torch.device, n_trials: int) -> None:
    import optuna

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        width = trial.suggest_categorical("width", [32, 64, 128, 256])
        spec = replace(
            BASE, name=f"optuna_{trial.number}",
            hidden=[max(16, width // (2 ** i)) for i in range(n_layers)],
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            emb_dim=trial.suggest_categorical("emb_dim", [2, 4, 8]),
            num_enc=trial.suggest_categorical("num_enc", ["std", "ple", "both"]),
            ple_bins=trial.suggest_categorical("ple_bins", [8, 16, 32]),
            batch_size=trial.suggest_categorical("batch_size", [1024, 2048, 4096]),
            max_epochs=40, patience=6)
        model, hist, info = fit(spec, 42, data, device)
        trial.set_user_attr("spec", asdict(spec))
        trial.set_user_attr("best_epoch", info["best_epoch"])
        return float(hist["val_deviance"].min())

    OUT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)
    best = study.best_trial.user_attrs["spec"]
    best["name"] = "optuna_best"
    (OUT / "optuna_best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"\nЛучшее в Optuna: val {study.best_value:.5f}\n{json.dumps(best, ensure_ascii=False, indent=2)}")


def run_optuna2(data: dict, device: torch.device, n_trials: int) -> None:
    """Второй круг: узкий поиск вокруг победителя первого (PLE, 1 слой, сильный dropout).
    Каждый вариант учится на двух seed, оценка — среднее: так меньше шанс выбрать «везучий» seed."""
    import optuna

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 2)
        width = trial.suggest_categorical("width", [64, 128, 256])
        spec = replace(
            BASE, name=f"optuna2_{trial.number}",
            hidden=[width] if n_layers == 1 else [width, width // 2],
            dropout=trial.suggest_float("dropout", 0.2, 0.5),
            lr=trial.suggest_float("lr", 5e-4, 2e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            num_enc=trial.suggest_categorical("num_enc", ["ple", "both"]),
            ple_bins=trial.suggest_categorical("ple_bins", [32, 48, 64, 96]),
            ple_dim=trial.suggest_categorical("ple_dim", [8, 16]),
            max_epochs=60, patience=8)
        devs = []
        for seed in (42, 43):
            _, hist, info = fit(spec, seed, data, device)
            devs.append(float(hist["val_deviance"].min()))
            trial.report(float(np.mean(devs)), len(devs))
        trial.set_user_attr("spec", asdict(spec))
        trial.set_user_attr("devs", devs)
        return float(np.mean(devs))

    OUT.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=7))
    study.enqueue_trial({"n_layers": 1, "width": 64, "dropout": 0.29, "lr": 1.05e-3, "weight_decay": 4e-5,
                         "num_enc": "ple", "ple_bins": 32, "ple_dim": 8})      # победитель первого круга
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    study.trials_dataframe().to_csv(OUT / "optuna2_trials.csv", index=False)
    best = study.best_trial.user_attrs["spec"]
    best["name"] = "optuna2_best"
    (OUT / "optuna2_best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"\nЛучшее во втором круге: val (среднее 2 seed) {study.best_value:.5f}\n{json.dumps(best, ensure_ascii=False, indent=2)}")


def run_testcheck(data: dict, device: torch.device, spec_path: Path, n_boot: int) -> None:
    """Однократная проверка на test. Решение зафиксировано заранее: конфигурация из spec_path,
    ансамбль из 3 сетей (seed 42, 43, 44). По итогам ничего не подкручиваем."""
    from src.baseline import glm_predict
    from src.data import group_ids, load_processed
    from src.evaluate import bootstrap_metrics, cb_freq, nn_freq
    from src.features import GLM_FREQ_CATS
    from src.train import load_model
    from catboost import CatBoostRegressor

    cfg = load_config("configs/train.yaml")
    df, _ = load_processed(load_config(cfg["data_config"]))
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    prep, glm = data["prep"], data["glm"]
    test = Split(prep, test_df, glm["columns"], device)
    y, e = test.y_np, test.exposure
    mu_null = data["freq_const"] * e

    spec = Spec(**json.loads(spec_path.read_text(encoding="utf-8")))
    spec = replace(spec, name="test_" + spec.name)
    members = []
    for seed in (42, 43, 44):
        model, _, info = fit(spec, seed, data, device)
        members.append(predict(model, test))
        print(f"→ seed {seed}: лучшая эпоха {info['best_epoch']}")
    new = "E5_new_cann"
    freqs = {
        "E0_constant": np.full(len(test_df), data["freq_const"]),
        "E1_glm_poisson": glm_predict(pd.Series(glm["params"], index=glm["columns"]),
                                      prep.glm_matrix(test_df, GLM_FREQ_CATS)),
    }
    old, _ = load_model(resolve_path("models/model.pt"))
    freqs["E3_cann_old"] = nn_freq(old.cpu(), prep, test_df, glm["columns"])
    cb = CatBoostRegressor()
    cb.load_model(str(resolve_path("models/catboost_freq.cbm")))
    freqs["CB_catboost"] = cb_freq(cb, prep, test_df)
    freqs[new] = np.mean(members, axis=0)
    for i, m in enumerate(members):
        freqs[f"E5 seed {42 + i}"] = m

    rows = [{"model": k, **frequency_report(y, f * e, e, mu_null)} for k, f in freqs.items()]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_check_metrics.csv", index=False)
    main_freqs = {k: v for k, v in freqs.items() if not k.startswith("E5 seed")}
    boot = bootstrap_metrics(y, e, main_freqs, mu_null, group_ids(test_df), n_boot,
                             np.random.default_rng(42), ref=new)
    boot.to_csv(OUT / "test_check_bootstrap.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nTEST:")
    print(table[["model", "poisson_deviance", "d2", "gini", "ae_ratio"]].round(5).to_string(index=False))
    b = boot[boot["metric"] == "poisson_deviance"]
    print("\nBootstrap: разность девиации (модель − новая CANN), 95 % ДИ, доля выборок, где новая лучше:")
    print(b[["model", "diff_vs_final", "diff_ci_low", "diff_ci_high", "share_final_better"]].round(5).to_string(index=False))


def resolve_path(rel: str) -> Path:
    from src.config import resolve
    return resolve(rel)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["ensemble", "reg", "ple", "extra", "optuna", "optuna2", "final", "testcheck"])
    ap.add_argument("--trials", type=int, default=40, help="число вариантов для Optuna")
    ap.add_argument("--final-spec", default=None, help="json-файл конфигурации для final (по умолчанию optuna_best.json)")
    ap.add_argument("--seeds", type=int, default=10, help="число seed для final")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)
    data = prepare_data(load_config("configs/train.yaml"), device, with_train=True)
    if a.group in GROUPS:
        specs, seeds = GROUPS[a.group]
        run(specs, seeds, data, device)
    elif a.group == "optuna":
        run_optuna(data, device, a.trials)
    elif a.group == "optuna2":
        run_optuna2(data, device, a.trials)
    elif a.group == "testcheck":
        run_testcheck(data, device, Path(a.final_spec) if a.final_spec else OUT / "optuna2_best.json", 1000)
    elif a.group == "final":
        path = Path(a.final_spec) if a.final_spec else OUT / "optuna_best.json"
        spec = Spec(**json.loads(path.read_text(encoding="utf-8")))
        spec = replace(spec, name="final_" + spec.name)
        run([spec], list(range(42, 42 + a.seeds)), data, device)
    if a.group not in ("optuna", "optuna2", "testcheck"):
        report(data)


if __name__ == "__main__":
    main()
