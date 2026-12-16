"""Этап 3: обучение нейросетей частоты убытков и ablation-эксперименты.

Для каждого эксперимента из configs/train.yaml и каждого seed:
    обучение с функцией потерь Пуассона (offset = log экспозиции), AdamW,
    ReduceLROnPlateau, early stopping по девиации на validation;
    сохранение лучших весов, истории обучения и метрик.
В конце выбирается лучшая конфигурация (средняя девиация на validation по seed);
итоговая модель — лучший запуск этой конфигурации или ансамбль всех её seed
(что лучше на validation) — сохраняется в models/model.pt.

Запуск:
    python -m src.train --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import env_info, load_config, resolve, set_seed
from src.data import load_processed
from src.features import GLM_FREQ_CATS, NN_NUM, Preprocessor
from src.metrics import frequency_report, poisson_deviance
from src.model import EnsembleNet, FrequencyNet, NetConfig, count_parameters, ple_edges


# --------------------------------------------------------------------------- данные
class Split:
    """Тензоры одной выборки на нужном устройстве."""

    def __init__(self, prep: Preprocessor, df: pd.DataFrame, glm_columns: list[str], device: torch.device):
        x_num, x_cat = prep.nn_arrays(df)
        x_glm = prep.glm_matrix(df, GLM_FREQ_CATS)[glm_columns].to_numpy(np.float32)
        self.x_num = torch.from_numpy(x_num).to(device)
        self.x_cat = torch.from_numpy(x_cat).to(device)
        self.x_glm = torch.from_numpy(x_glm).to(device)
        self.y = torch.from_numpy(df["ClaimNb"].to_numpy(np.float32)).to(device)
        self.log_e = torch.from_numpy(np.log(df["Exposure"].to_numpy(np.float32))).to(device)
        self.exposure = df["Exposure"].to_numpy()
        self.y_np = df["ClaimNb"].to_numpy(float)

    def __len__(self) -> int:
        return len(self.y)


@torch.no_grad()
def predict_freq(model: nn.Module, s: Split, batch: int = 65536) -> np.ndarray:
    """Прогноз частоты убытков в год."""
    model.eval()
    out = [torch.exp(model(s.x_num[i:i + batch], s.x_cat[i:i + batch], s.x_glm[i:i + batch])).cpu()
           for i in range(0, len(s), batch)]
    return torch.cat(out).numpy().astype(float)


# --------------------------------------------------------------------------- обучение
def build_model(exp: dict[str, Any], prep: Preprocessor, glm_params: torch.Tensor, init_log_freq: float,
                x_num_train: np.ndarray | None = None) -> FrequencyNet:
    num_enc = exp.get("num_enc", "std")
    edges = []
    if num_enc != "std":
        if x_num_train is None:
            raise ValueError("Для PLE нужны числовые признаки train (границы интервалов)")
        edges = ple_edges(x_num_train, exp["ple_bins"])
    cfg = NetConfig(
        n_num=len(NN_NUM),
        cat_cardinalities=prep.cat_cardinalities(),
        emb_dim=exp["emb_dim"],
        hidden=list(exp["hidden"]),
        dropout=exp["dropout"],
        cann=exp["cann"],
        n_glm=len(glm_params) if exp["cann"] else 0,
        glm_trainable=exp["glm_trainable"],
        num_enc=num_enc,
        ple_dim=exp.get("ple_dim", 8),
        ple_edges=edges,
    )
    return FrequencyNet(cfg, init_log_freq=init_log_freq, glm_params=glm_params if exp["cann"] else None)


def train_one(exp: dict[str, Any], seed: int, train: Split, val: Split, prep: Preprocessor,
              glm_params: torch.Tensor, freq_const: float, device: torch.device) -> tuple[FrequencyNet, pd.DataFrame, dict]:
    set_seed(seed)
    model = build_model(exp, prep, glm_params, float(np.log(freq_const)), train.x_num.cpu().numpy()).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=exp["lr"], weight_decay=exp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=exp["lr_factor"], patience=exp["lr_patience"])
    loss_fn = nn.PoissonNLLLoss(log_input=True, full=False)
    gen = torch.Generator().manual_seed(seed)

    best_dev, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, exp["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(train), generator=gen).to(device)
        total = 0.0
        for idx in perm.split(exp["batch_size"]):
            eta = model(train.x_num[idx], train.x_cat[idx], train.x_glm[idx]) + train.log_e[idx]
            loss = loss_fn(eta, train.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        dev_train = poisson_deviance(train.y_np, predict_freq(model, train) * train.exposure)
        freq_val = predict_freq(model, val)
        dev_val = poisson_deviance(val.y_np, freq_val * val.exposure)
        lr = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": total / len(train), "train_deviance": dev_train,
                        "val_deviance": dev_val, "lr": lr})
        sched.step(dev_val)

        if dev_val < best_dev - 1e-6:
            best_dev, best_epoch, wait = dev_val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if epoch == 1 or epoch % 5 == 0 or wait >= exp["patience"]:
            print(f"  {exp['name']} seed={seed} эпоха {epoch:2d}: train {dev_train:.5f}  val {dev_val:.5f}  lr {lr:.5f}")
        if wait >= exp["patience"]:
            break

    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "epochs_run": epoch, "fit_seconds": round(time.perf_counter() - t0, 1),
            "n_params": count_parameters(model)}
    return model, pd.DataFrame(history), info


# --------------------------------------------------------------------------- эксперименты
def prepare_data(cfg: dict[str, Any], device: torch.device, with_train: bool = True) -> dict[str, Any]:
    """Данные, препроцессинг (по train) и коэффициенты GLM из этапа 2."""
    df, _ = load_processed(load_config(cfg["data_config"]))
    train_df, val_df = df[df["split"] == "train"], df[df["split"] == "val"]
    prep = Preprocessor().fit(train_df)
    with open(resolve(cfg["models_dir"]) / "glm_freq.json", encoding="utf-8") as f:
        glm = json.load(f)
    return {
        "prep": prep, "glm": glm, "glm_params": torch.tensor(glm["params"], dtype=torch.float32),
        "freq_const": float(train_df["ClaimNb"].sum() / train_df["Exposure"].sum()),
        "train": Split(prep, train_df, glm["columns"], device) if with_train else None,
        "val": Split(prep, val_df, glm["columns"], device), "val_df": val_df,
    }


def load_results(cfg: dict[str, Any]) -> dict[str, Any]:
    """Результаты уже проведённых экспериментов (без переобучения)."""
    reports_dir, models_dir = resolve(cfg["reports_dir"]), resolve(cfg["models_dir"])
    data = prepare_data(cfg, torch.device("cpu"), with_train=False)
    runs = pd.read_csv(reports_dir / "experiments_runs.csv")
    ens_path = reports_dir / "experiments_ensembles.csv"
    ensembles = pd.read_csv(ens_path) if ens_path.exists() else pd.DataFrame()
    with open(models_dir / "model_selection.json", encoding="utf-8") as f:
        best = json.load(f)
    return {"runs": runs, "summary": summarize(runs), "ensembles": ensembles, "best": best,
            "prep": data["prep"], "val": data["val"],
            "val_df": data["val_df"], "freq_const": data["freq_const"]}


def run_experiments(cfg: dict[str, Any], only: list[str] | None = None, seeds: list[int] | None = None) -> dict[str, Any]:
    device = torch.device("cuda" if cfg["device"] == "auto" and torch.cuda.is_available() else
                          ("cpu" if cfg["device"] == "auto" else cfg["device"]))
    seeds = seeds or cfg["seeds"]
    models_dir, reports_dir = resolve(cfg["models_dir"]), resolve(cfg["reports_dir"])
    ckpt_dir, hist_dir, pred_dir = models_dir / "experiments", reports_dir / "experiments", reports_dir / "predictions"
    for d in (ckpt_dir, hist_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    data = prepare_data(cfg, device)
    prep, glm, glm_params, freq_const = data["prep"], data["glm"], data["glm_params"], data["freq_const"]
    train, val, val_df = data["train"], data["val"], data["val_df"]
    mu_null = np.full(len(val), freq_const) * val.exposure
    print(f"Устройство: {device}; train {len(train)}, val {len(val)}")

    experiments = [{**cfg["defaults"], **e} for e in cfg["experiments"] if not only or e["name"] in only]
    rows = []
    for exp in experiments:
        for seed in seeds:
            model, hist, info = train_one(exp, seed, train, val, prep, glm_params, freq_const, device)
            freq_val = predict_freq(model, val)
            rows.append({"experiment": exp["name"], "seed": seed,
                         **frequency_report(val.y_np, freq_val * val.exposure, val.exposure, mu_null), **info})
            run_id = f"{exp['name']}_seed{seed}"
            hist.to_csv(hist_dir / f"{run_id}_history.csv", index=False)
            np.save(pred_dir / f"val_{run_id}.npy", freq_val)
            torch.save({"state_dict": model.state_dict(), "net_config": model.cfg.to_dict(),
                        "experiment": exp, "seed": seed, "glm_columns": glm["columns"]}, ckpt_dir / f"{run_id}.pt")
            print(f"→ {run_id}: val deviance {rows[-1]['poisson_deviance']:.5f}, D² {rows[-1]['d2']:.4f}, "
                  f"Gini {rows[-1]['gini']:.4f}, лучшая эпоха {info['best_epoch']}, {info['fit_seconds']} с")

    runs = pd.DataFrame(rows)
    runs_path = reports_dir / "experiments_runs.csv"
    if runs_path.exists():  # дописываем к прошлым запускам, заменяя повторённые
        old = pd.read_csv(runs_path)
        old = old[~old.set_index(["experiment", "seed"]).index.isin(runs.set_index(["experiment", "seed"]).index)]
        runs = pd.concat([old, runs], ignore_index=True)
    runs.to_csv(runs_path, index=False)

    summary = summarize(runs)
    summary.to_csv(reports_dir / "experiments_summary.csv", index=False)
    ensembles = ensemble_metrics(runs, pred_dir, val, mu_null)
    ensembles.to_csv(reports_dir / "experiments_ensembles.csv", index=False)
    best = select_best(runs, ensembles, ckpt_dir, models_dir, cfg.get("final_experiment"))

    with open(reports_dir / "train_run.json", "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "device": str(device), "env": env_info(), "best": best}, f,
                  ensure_ascii=False, indent=2, default=str)
    return {"runs": runs, "summary": summary, "best": best, "prep": prep, "val": val, "val_df": val_df,
            "freq_const": freq_const}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Среднее и разброс по seed для каждой конфигурации."""
    g = runs.groupby("experiment", sort=False)
    out = g.agg(
        deviance_mean=("poisson_deviance", "mean"), deviance_std=("poisson_deviance", "std"),
        d2_mean=("d2", "mean"), d2_std=("d2", "std"),
        gini_mean=("gini", "mean"), gini_std=("gini", "std"),
        ae_ratio_mean=("ae_ratio", "mean"),
        best_epoch_mean=("best_epoch", "mean"), fit_seconds_mean=("fit_seconds", "mean"),
        n_params=("n_params", "first"), n_seeds=("seed", "count"),
    ).reset_index()
    return out.sort_values("deviance_mean").reset_index(drop=True)


def ensemble_metrics(runs: pd.DataFrame, pred_dir: Path, val: Split, mu_null: np.ndarray) -> pd.DataFrame:
    """Метрики ансамбля: средняя частота по всем seed одной конфигурации."""
    rows = []
    for name, part in runs.groupby("experiment", sort=False):
        files = [pred_dir / f"val_{name}_seed{int(sd)}.npy" for sd in part["seed"]]
        if len(files) < 2 or not all(f.exists() for f in files):
            continue
        freq = np.mean([np.load(f) for f in files], axis=0)
        rows.append({"experiment": name, "n_members": len(files),
                     **frequency_report(val.y_np, freq * val.exposure, val.exposure, mu_null)})
    return pd.DataFrame(rows).sort_values("poisson_deviance").reset_index(drop=True) if rows else pd.DataFrame()


def select_best(runs: pd.DataFrame, ensembles: pd.DataFrame, ckpt_dir: Path, models_dir: Path,
                final: str | None = None) -> dict[str, Any]:
    """Выбор итоговой модели по девиации на validation.

    Кандидаты: лучший одиночный запуск лучшей (по среднему) конфигурации и
    ансамбль seed этой же конфигурации. Итог сохраняется в models/model.pt.
    final — конфигурация, выбранная заранее (ключ final_experiment в конфиге): тогда берётся её ансамбль.
    """
    metric_keys = ("poisson_deviance", "d2", "gini", "ae_ratio")
    if final and final in set(ensembles.get("experiment", [])):
        ens = ensembles.set_index("experiment").loc[final]
        seeds = sorted(int(x) for x in runs.loc[runs["experiment"] == final, "seed"])
        best = {"type": "ensemble", "experiment": final, "seeds": seeds, "preselected": True,
                "val_metrics": {k: float(ens[k]) for k in metric_keys}}
        best["run_ids"] = [f"{final}_seed{sd}" for sd in seeds]
        best["run_id"] = f"{final}_ensemble"
        members = [torch.load(ckpt_dir / f"{r}.pt", map_location="cpu", weights_only=False) for r in best["run_ids"]]
        torch.save({"type": "ensemble", "members": members}, models_dir / "model.pt")
        with open(models_dir / "model_selection.json", "w", encoding="utf-8") as f:
            json.dump(best, f, ensure_ascii=False, indent=2)
        return best
    best_exp = runs.groupby("experiment")["poisson_deviance"].mean().idxmin()
    part = runs[runs["experiment"] == best_exp].sort_values("poisson_deviance")
    single = part.iloc[0]
    candidates = [{"type": "single", "experiment": best_exp, "seeds": [int(single["seed"])],
                   "val_metrics": {k: float(single[k]) for k in metric_keys}}]
    if not ensembles.empty:
        ens_names = {best_exp, ensembles.iloc[0]["experiment"]} & set(ensembles["experiment"])
        for name in ens_names:  # ансамбль лучшей конфигурации и лучший ансамбль вообще
            ens = ensembles.set_index("experiment").loc[name]
            seeds = sorted(int(x) for x in runs.loc[runs["experiment"] == name, "seed"])
            candidates.append({"type": "ensemble", "experiment": name, "seeds": seeds,
                               "val_metrics": {k: float(ens[k]) for k in metric_keys}})
    best = dict(min(candidates, key=lambda c: c["val_metrics"]["poisson_deviance"]))
    best["run_ids"] = [f"{best['experiment']}_seed{sd}" for sd in best["seeds"]]
    best["run_id"] = best["run_ids"][0] if best["type"] == "single" else f"{best['experiment']}_ensemble"
    best["candidates"] = candidates

    members = [torch.load(ckpt_dir / f"{r}.pt", map_location="cpu", weights_only=False) for r in best["run_ids"]]
    torch.save({"type": best["type"], "members": members}, models_dir / "model.pt")
    with open(models_dir / "model_selection.json", "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
    return best


def _net_from_checkpoint(ckpt: dict[str, Any]) -> FrequencyNet:
    cfg = NetConfig(**ckpt["net_config"])
    model = FrequencyNet(cfg, glm_params=torch.zeros(cfg.n_glm) if cfg.cann else None)
    model.load_state_dict(ckpt["state_dict"])
    return model


def load_model(path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict[str, Any]]:
    """Восстанавливает сеть из чекпоинта: одиночного запуска или итоговой модели (models/model.pt)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "members" in ckpt:
        nets = [_net_from_checkpoint(m) for m in ckpt["members"]]
        model = nets[0] if len(nets) == 1 else EnsembleNet(nets)
    else:
        model = _net_from_checkpoint(ckpt)
    return model.eval(), ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение нейросетей частоты убытков")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--only", nargs="*", help="запустить только указанные эксперименты")
    parser.add_argument("--seeds", nargs="*", type=int, help="переопределить список seed")
    args = parser.parse_args()
    out = run_experiments(load_config(args.config), only=args.only, seeds=args.seeds)
    print(out["summary"].to_string(index=False))
    print("Лучшая модель:", out["best"])


if __name__ == "__main__":
    main()
