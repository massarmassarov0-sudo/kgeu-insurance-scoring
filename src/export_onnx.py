"""Этап 5: экспорт итоговой модели в ONNX, проверка эквивалентности, замер latency.

Что делает скрипт:
    1. Экспортирует ансамбль CANN (models/model.pt) в models/model.onnx: opset 17,
       динамическая ось batch, три выхода (log_freq, freq, member_freq).
    2. Записывает в ONNX метаданные: входы, выходы, предобработку, постобработку, версию.
    3. Проверяет эквивалентность на validation, на батчах разного размера:
       PyTorch + предобработка pandas (как при обучении) против
       ONNX Runtime + предобработка numpy (как в web-приложении).
    4. Замеряет latency (p50/p95/p99) ONNX Runtime и PyTorch на CPU (и на GPU, если доступен).
    5. Пробует динамическое квантование INT8: размер и потеря точности.
    6. Сохраняет models/model_card.json (+ .md) и отчёты reports/onnx_*.csv, reports/onnx_export.json.

Запуск:
    python -m src.export_onnx --config configs/export.yaml
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import __version__
from src.config import env_info, load_config, resolve, set_seed
from src.data import FEATURES, load_processed
from src.evaluate import FINAL
from src.features import GLM_FREQ_CATS, Preprocessor
from src.inference import FrequencyModel, PolicyEncoder
from src.metrics import frequency_report
from src.model import EnsembleNet, count_parameters
from src.train import load_model

INPUT_NAMES = ["x_num", "x_cat", "x_glm"]
OUTPUT_NAMES = ["log_freq", "freq", "member_freq"]


class ExportWrapper(nn.Module):
    """Ансамбль с тремя выходами: log частоты, частота и частота каждой сети."""

    def __init__(self, model: nn.Module):
        super().__init__()
        members = list(model.members) if isinstance(model, EnsembleNet) else [model]
        self.members = nn.ModuleList(members)
        self.register_buffer("log_k", torch.tensor(float(np.log(len(members)))))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, x_glm: torch.Tensor):
        etas = torch.stack([m(x_num, x_cat, x_glm) for m in self.members], dim=1)   # [batch, K]
        log_freq = torch.logsumexp(etas, dim=1) - self.log_k
        return log_freq, torch.exp(log_freq), torch.exp(etas)


def describe_net(net: nn.Module) -> str:
    """Короткое описание сети для model card: кодирование чисел и слои."""
    c = net.cfg
    enc = {"std": "числа как есть", "ple": "числа через PLE", "both": "числа как есть + PLE"}[c.num_enc]
    if c.num_enc != "std":
        bins = [len(e) - 1 for e in c.ple_edges]
        enc += f" (до {max(bins)} интервалов на признак, всего {sum(bins)} → по {c.ple_dim} чисел)"
    width = net.body[0].in_features if len(net.body) else net.head.in_features
    layers = "→".join([str(width)] + [str(h) for h in c.hidden] + ["1"])
    drop = f", dropout {c.dropout:.2f}" if c.dropout else ""
    return f"MLP {layers} (ReLU{drop}; {enc})"


def export(wrapper: nn.Module, n_num: int, n_cat: int, n_glm: int, path: Path, opset: int = 17) -> str:
    """Экспорт в ONNX с динамической осью batch. Возвращает использованный экспортёр."""
    wrapper.eval()
    dummy = (torch.zeros(2, n_num), torch.ones(2, n_cat, dtype=torch.long), torch.zeros(2, n_glm))
    axes = {name: {0: "batch"} for name in INPUT_NAMES + OUTPUT_NAMES}
    kwargs = dict(input_names=INPUT_NAMES, output_names=OUTPUT_NAMES, dynamic_axes=axes, opset_version=opset)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(wrapper, dummy, str(path), do_constant_folding=True, dynamo=False, **kwargs)
        return "torchscript"
    except TypeError:            # старые версии torch без аргумента dynamo
        torch.onnx.export(wrapper, dummy, str(path), do_constant_folding=True, **kwargs)
        return "torchscript"
    except Exception as exc:     # noqa: BLE001 — в новых версиях остаётся только dynamo-экспортёр
        print(f"TorchScript-экспорт недоступен ({exc}); используется dynamo")
        torch.onnx.export(wrapper, dummy, str(path), dynamo=True, **kwargs)
        return "dynamo"


def add_metadata(path: Path, meta: dict[str, Any]) -> None:
    import onnx

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    del model.metadata_props[:]
    for k, v in meta.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    model.producer_name = "kgeu-insurance-scoring"
    model.model_version = int(__version__.split(".")[0] or 1)
    model.doc_string = meta["description"]
    onnx.save(model, str(path))


def latency(fn: Callable[[], Any], warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - t0) * 1000
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "mean_ms": float(times.mean()), "runs": runs, "warmup": warmup}


def torch_inputs(prep: Preprocessor, df: pd.DataFrame, glm_columns: list[str]) -> tuple[torch.Tensor, ...]:
    """Предобработка как при обучении (pandas)."""
    x_num, x_cat = prep.nn_arrays(df)
    x_glm = prep.glm_matrix(df, GLM_FREQ_CATS)[glm_columns].to_numpy(np.float32)
    return torch.from_numpy(x_num), torch.from_numpy(x_cat), torch.from_numpy(np.ascontiguousarray(x_glm))


def run_export(cfg: dict[str, Any]) -> dict[str, Any]:
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    models_dir, reports_dir = resolve(cfg["models_dir"]), resolve(cfg["reports_dir"])
    onnx_path = models_dir / "model.onnx"
    torch.set_num_threads(cfg["latency"]["torch_threads"])

    # 1. экспорт
    model, _ = load_model(models_dir / "model.pt")
    wrapper = ExportWrapper(model).eval()
    prep = Preprocessor.load(models_dir / "preprocessor.json")
    glm = json.loads((models_dir / "glm_freq.json").read_text(encoding="utf-8"))
    cols = glm["columns"]
    n_num, n_cat, n_glm = len(prep.num_mean), len(prep.cat_vocab), len(cols)
    exporter = export(wrapper, n_num, n_cat, n_glm, onnx_path, cfg["opset"])
    selection = json.loads((models_dir / "model_selection.json").read_text(encoding="utf-8"))
    preprocessor_json = json.loads((models_dir / "preprocessor.json").read_text(encoding="utf-8"))

    inputs_meta = [
        {"name": "x_num", "dtype": "float32", "shape": ["batch", n_num],
         "description": "стандартизованные " + ", ".join(preprocessor_json["nn_num"]) + " (среднее и ст. отклонение по train)"},
        {"name": "x_cat", "dtype": "int64", "shape": ["batch", n_cat],
         "description": "индексы " + ", ".join(preprocessor_json["nn_cat"]) + " в словаре (0 — неизвестное значение)"},
        {"name": "x_glm", "dtype": "float32", "shape": ["batch", n_glm],
         "description": "строка матрицы тарифной формулы: const, log(BonusMalus), log(Density), dummy-признаки"},
    ]
    outputs_meta = [
        {"name": "log_freq", "dtype": "float32", "shape": ["batch"], "description": "log ожидаемой частоты убытков в год"},
        {"name": "freq", "dtype": "float32", "shape": ["batch"], "description": "ожидаемая частота убытков в год (среднее ансамбля)"},
        {"name": "member_freq", "dtype": "float32", "shape": ["batch", len(wrapper.members)],
         "description": "частота убытков по каждой сети ансамбля"},
    ]
    meta = {
        "description": "CANN: тарифная формула GLM Пуассона + MLP-поправка, ансамбль "
                       f"{len(wrapper.members)} сетей; частота убытков ОСАГО (freMTPL2)",
        "version": __version__, "created": date.today().isoformat(),
        "inputs": inputs_meta, "outputs": outputs_meta,
        "raw_features": FEATURES, "glm_columns": cols,
        "preprocessing": "src/inference.py: PolicyEncoder по models/preprocessor.json "
                         "(ограничение значений, логарифмы, стандартизация, словари категорий, интервалы GLM)",
        "postprocessing": "ожидаемое число убытков = freq × экспозиция (лет); чистая премия = freq × средний убыток "
                          "(models/severity.json)",
        "train_selection": {k: selection[k] for k in ("type", "experiment", "seeds")},
    }
    add_metadata(onnx_path, meta)
    print(f"ONNX-модель: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} КБ), экспортёр {exporter}")

    # 2. эквивалентность на validation, батчи разного размера
    fm = FrequencyModel(models_dir)
    df, _ = load_processed(load_config(cfg["data_config"]))
    val = df[df["split"] == "val"].reset_index(drop=True)
    encoder = PolicyEncoder.from_dir(models_dir)
    policies = val[FEATURES].to_dict("records")

    t_num, t_cat, t_glm = torch_inputs(prep, val, cols)
    with torch.no_grad():
        ref = model(t_num, t_cat, t_glm).numpy().astype(np.float64)            # log частоты, PyTorch
    x = encoder.encode(policies)
    prep_diff = {"x_num_max_abs_diff": float(np.abs(x["x_num"] - t_num.numpy()).max()),
                 "x_cat_mismatches": int((x["x_cat"] != t_cat.numpy()).sum()),
                 "x_glm_max_abs_diff": float(np.abs(x["x_glm"].astype(np.float32) - t_glm.numpy()).max())}

    rows = []
    for bs in cfg["batch_sizes"] + [len(val)]:
        idx = rng.choice(len(val), bs, replace=False) if bs < len(val) else np.arange(len(val))
        out = fm.run({k: v[idx] for k, v in x.items()})                       # ONNX + numpy
        with torch.no_grad():
            members_t = torch.stack([m(t_num[idx], t_cat[idx], t_glm[idx]) for m in wrapper.members], 1).exp().numpy()
        rows.append({
            "batch_size": int(bs),
            "log_freq_max_abs_diff": float(np.abs(out["log_freq"] - ref[idx]).max()),
            "freq_max_abs_diff": float(np.abs(out["freq"] - np.exp(ref[idx])).max()),
            "freq_max_rel_diff": float((np.abs(out["freq"] - np.exp(ref[idx])) / np.exp(ref[idx])).max()),
            "member_freq_max_abs_diff": float(np.abs(out["member_freq"] - members_t).max()),
        })
    equiv = pd.DataFrame(rows)
    tol = cfg["tolerance"]
    passed = bool((equiv[["log_freq_max_abs_diff", "freq_max_abs_diff"]] <= tol).all().all()
                  and prep_diff["x_cat_mismatches"] == 0)
    equiv.to_csv(reports_dir / "onnx_equivalence.csv", index=False)

    y, e = val["ClaimNb"].to_numpy(float), val["Exposure"].to_numpy()
    freq_const = float(df.loc[df["split"] == "train", "ClaimNb"].sum() / df.loc[df["split"] == "train", "Exposure"].sum())
    mu_null = np.full(len(val), freq_const) * e
    onnx_freq = fm.run(x)["freq"].astype(float)
    val_metrics = {"pytorch": frequency_report(y, np.exp(ref) * e, e, mu_null),
                   "onnx": frequency_report(y, onnx_freq * e, e, mu_null)}
    print(equiv.to_string(index=False))
    print(f"Эквивалентность (допуск {tol}): {'пройдена' if passed else 'НЕ пройдена'}")

    # 3. latency
    lat_cfg = cfg["latency"]
    lat_rows = []
    import onnxruntime as ort

    providers = [("CPU", ["CPUExecutionProvider"])]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.append(("GPU", ["CUDAExecutionProvider", "CPUExecutionProvider"]))
    for device, prov in providers:
        sess = FrequencyModel(models_dir, providers=prov, intra_op_threads=lat_cfg["ort_threads"])
        for bs, runs in zip(lat_cfg["batch_sizes"], lat_cfg["runs"]):
            idx = rng.choice(len(val), bs, replace=False)
            feed = {k: v[idx] for k, v in x.items()}
            lat_rows.append({"engine": "ONNX Runtime", "device": device, "batch_size": bs, "what": "модель",
                             **latency(lambda: sess.run(feed), lat_cfg["warmup"], runs)})
        one = [policies[0]]
        lat_rows.append({"engine": "ONNX Runtime", "device": device, "batch_size": 1, "what": "предобработка + модель",
                         **latency(lambda: sess.predict(one), lat_cfg["warmup"], lat_cfg["runs"][0])})
    torch_devices = [("CPU", torch.device("cpu"))] + ([("GPU", torch.device("cuda"))] if torch.cuda.is_available() else [])
    for device, dev in torch_devices:
        net = ExportWrapper(model).to(dev).eval()
        for bs, runs in zip(lat_cfg["batch_sizes"], lat_cfg["runs"]):
            idx = torch.from_numpy(rng.choice(len(val), bs, replace=False))
            args = (t_num[idx].to(dev), t_cat[idx].to(dev), t_glm[idx].to(dev))

            def call(a=args):
                with torch.no_grad():
                    r = net(*a)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                return r
            lat_rows.append({"engine": "PyTorch", "device": device, "batch_size": bs, "what": "модель",
                             **latency(call, lat_cfg["warmup"], runs)})
    lat = pd.DataFrame(lat_rows)
    lat["per_policy_us"] = lat["p50_ms"] * 1000 / lat["batch_size"]
    lat.to_csv(reports_dir / "onnx_latency.csv", index=False)
    print(lat[["engine", "device", "what", "batch_size", "p50_ms", "p95_ms", "p99_ms"]].to_string(index=False))

    # 4. квантование INT8 (эксперимент)
    quant = {"applied_to_final_model": False}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = models_dir / "model_int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
        q_model = FrequencyModel(models_dir, model_file=q_path.name)
        q_freq = q_model.run(x)["freq"].astype(float)
        quant.update({
            "size_kb": q_path.stat().st_size / 1024,
            "freq_max_abs_diff_vs_fp32": float(np.abs(q_freq - onnx_freq).max()),
            "freq_max_rel_diff_vs_fp32": float((np.abs(q_freq - onnx_freq) / onnx_freq).max()),
            "val_metrics": frequency_report(y, q_freq * e, e, mu_null),
        })
        q_path.unlink()          # итоговая модель — float32; INT8-файл не сохраняем
    except Exception as exc:     # noqa: BLE001
        quant["error"] = str(exc)
    print("Квантование INT8:", {k: v for k, v in quant.items() if k != "val_metrics"})

    # 5. шкала риск-скора: перцентили прогнозной частоты на validation
    risk_quantiles = np.quantile(onnx_freq, np.linspace(0, 1, 101)).tolist()

    sizes = {"model_pt_kb": (models_dir / "model.pt").stat().st_size / 1024, "model_onnx_kb": onnx_path.stat().st_size / 1024}
    test_metrics = None
    tm_path = reports_dir / "test_metrics.csv"
    if tm_path.exists():
        tm = pd.read_csv(tm_path).set_index("model")
        if FINAL in tm.index:
            test_metrics = tm.loc[FINAL, ["poisson_deviance", "d2", "gini", "ae_ratio"]].astype(float).to_dict()
    card = {
        "name": "kgeu-insurance-scoring: частота убытков ОСАГО (CANN-ансамбль)",
        "version": __version__, "created": date.today().isoformat(),
        "task": "регрессия ожидаемого числа убытков в год (пуассоновская), скоринг риска полиса",
        "data": "freMTPL2 (OpenML 41214/41215, CASdatasets), французский портфель ОСАГО, 678 013 полисов",
        "architecture": selection["experiment"] + f": тарифная формула GLM ({n_glm} коэффициентов) + {describe_net(wrapper.members[0])}, "
                        f"ансамбль {len(wrapper.members)} сетей (seed {', '.join(map(str, selection['seeds']))})",
        "n_parameters": count_parameters(model),
        "onnx": {"file": "models/model.onnx", "opset": cfg["opset"], "exporter": exporter, "dynamic_batch": True,
                 "inputs": inputs_meta, "outputs": outputs_meta},
        "preprocessing": meta["preprocessing"], "postprocessing": meta["postprocessing"],
        "sizes_kb": sizes, "equivalence": {"tolerance": tol, "passed": passed, **prep_diff,
                                          "max_log_freq_diff": float(equiv["log_freq_max_abs_diff"].max()),
                                          "max_freq_diff": float(equiv["freq_max_abs_diff"].max())},
        "latency_ms": lat.to_dict("records"),
        "quantization": quant,
        "metrics": {"validation": val_metrics["onnx"], "test": test_metrics},
        "risk_score_quantiles": risk_quantiles,
        "intended_use": "ранжирование полисов по риску и расчёт рисковой части тарифа с объяснением "
                        "«тарифная формула × поправка сети»; учебный проект",
        "limitations": [
            "предсказывает средний риск группы похожих полисов, а не исход для конкретного водителя",
            "один французский портфель без дат: устойчивость во времени не проверена, перенос на другой рынок требует переобучения",
            "размер убытка почти не зависит от признаков; для молодых водителей премия неточна",
            "запрещённые признаки (пол) в данных отсутствуют; возраст используется, точность по возрастам контролируется",
        ],
        "env": {**env_info(), "platform": platform.platform()},
    }
    (models_dir / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

    run = {"config": cfg, "exporter": exporter, "sizes_kb": sizes, "equivalence_passed": passed,
           "preprocessing_equivalence": prep_diff, "val_metrics": val_metrics, "quantization": quant,
           "providers_available": ort.get_available_providers(), "onnxruntime": ort.__version__,
           "torch": torch.__version__, "env": env_info()}
    (reports_dir / "onnx_export.json").write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    from src.model_card import write as write_card_md
    write_card_md(models_dir, reports_dir)
    print(f"Model card: {models_dir / 'model_card.json'}, {models_dir / 'model_card.md'}")
    return {"equivalence": equiv, "latency": lat, "run": run, "card": card}


COMPARE_MLP = "E2_mlp_onehot"   # MLP без формулы — ступень E2 лестницы моделей (в web-приложении для сравнения)


def export_compare_mlp(cfg: dict[str, Any], name: str = COMPARE_MLP) -> Path | None:
    """Экспорт ансамбля MLP (E2, 3 seed) в models/mlp.onnx с теми же входами и выходами, что у итоговой модели.

    В web-приложении сотрудник может сравнить три модели одного полиса: тарифную формулу, MLP и CANN.
    Проверка: ONNX совпадает с PyTorch на случайных входах (допуск 1e-4 по log частоты)."""
    models_dir = resolve(cfg["models_dir"])
    paths = sorted((models_dir / "experiments").glob(f"{name}_seed*.pt"))
    if not paths:
        print(f"Нет чекпоинтов {name} — mlp.onnx не создан")
        return None
    nets = [load_model(p)[0] for p in paths]
    wrapper = ExportWrapper(EnsembleNet(nets) if len(nets) > 1 else nets[0]).eval()
    prep = Preprocessor.load(models_dir / "preprocessor.json")
    cols = json.loads((models_dir / "glm_freq.json").read_text(encoding="utf-8"))["columns"]
    n_num, n_cat, n_glm = len(prep.num_mean), len(prep.cat_vocab), len(cols)
    path = models_dir / "mlp.onnx"
    export(wrapper, n_num, n_cat, n_glm, path, cfg["opset"])
    add_metadata(path, {
        "description": f"MLP без тарифной формулы ({name}), ансамбль {len(nets)} сетей; частота убытков ОСАГО",
        "version": __version__, "created": date.today().isoformat(), "experiment": name,
        "seeds": [int(p.stem.rsplit("seed", 1)[1]) for p in paths], "n_params": count_parameters(wrapper),
        "description_net": describe_net(nets[0]),
    })
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x_num = rng.normal(size=(64, n_num)).astype(np.float32)
    x_cat = np.stack([rng.integers(0, len(v) + 1, 64) for v in prep.cat_vocab.values()], axis=1).astype(np.int64)
    x_glm = rng.integers(0, 2, size=(64, n_glm)).astype(np.float32)
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(x_num), torch.from_numpy(x_cat), torch.from_numpy(x_glm))[0].numpy()
    sess = ort.InferenceSession(str(path))
    feed = {"x_num": x_num, "x_cat": x_cat, "x_glm": x_glm}     # MLP не использует x_glm — вход удаляется при экспорте
    got = sess.run(["log_freq"], {i.name: feed[i.name] for i in sess.get_inputs()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-4:
        raise SystemExit(f"mlp.onnx не совпадает с PyTorch: {diff:.2e}")
    print(f"ONNX-модель для сравнения: {path} ({path.stat().st_size / 1024:.1f} КБ), |Δlog| {diff:.1e}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт итоговой модели в ONNX")
    parser.add_argument("--config", default="configs/export.yaml")
    parser.add_argument("--only-mlp", action="store_true", help="экспортировать только MLP для сравнения")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.only_mlp:
        export_compare_mlp(cfg)
        return
    out = run_export(cfg)
    export_compare_mlp(cfg)
    if not out["run"]["equivalence_passed"]:
        raise SystemExit("Эквивалентность PyTorch и ONNX не подтверждена")


if __name__ == "__main__":
    main()
