"""Выгрузка CatBoost для web-приложения: models/catboost_freq.cbm → models/catboost_lite.json.gz.

    python -m src.export_catboost

Библиотека catboost нужна только здесь. ONNX для этой модели недоступен: catboost не экспортирует в ONNX модели
с категориальными признаками. После выгрузки прогноз сверяется с оригиналом на случайных полисах; часть полисов
с эталонными ответами сохраняется для автотеста.
"""

from __future__ import annotations

import argparse
import gzip
import json
import runpy
import tempfile
from pathlib import Path

import numpy as np

from src.catboost_lite import CAT, NUM, CatBoostLite
from src.inference import VALID_RANGES, PolicyEncoder

TOLERANCE = 1e-6


def convert(cbm: Path, vocab: dict[str, list[str]]) -> dict:
    from catboost import CatBoostRegressor, Pool

    model = CatBoostRegressor()
    model.load_model(str(cbm))
    n = max(len(vocab[c]) for c in CAT)             # пул нужен экспортёру, чтобы сохранить хэши всех категорий
    rows = [[6, 5, 45, 50, 6.0] + [vocab[c][i % len(vocab[c])] for c in CAT] for i in range(n)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        model.save_model(str(path), format="python", pool=Pool(rows, cat_features=list(range(5, 9))))
        ns = runpy.run_path(str(path))
    m, ctrs = ns["catboost_model"], ns["catboost_model"].model_ctrs

    assert m.dimension == 1 and list(m.float_features_index) == list(range(5))
    depth = max(max(m.tree_depth), 1)
    out = {"split_feature": [], "split_border": [], "split_xor": [], "split_used": [], "leaf_start": []}
    s = leaf = 0
    for d in m.tree_depth:
        pad = [0] * (depth - d)
        out["split_feature"].append(list(m.tree_split_feature_index[s:s + d]) + pad)
        out["split_border"].append(list(m.tree_split_border[s:s + d]) + pad)
        out["split_xor"].append(list(m.tree_split_xor_mask[s:s + d]) + pad)
        out["split_used"].append([1] * d + pad)
        out["leaf_start"].append(leaf)
        s, leaf = s + d, leaf + (1 << d)

    projections, used = [], set()
    for c in ctrs.compressed_model_ctrs:
        items = []
        for x in c.model_ctrs:
            assert x.base_ctr_type in ("Borders", "Counter"), x.base_ctr_type
            key = str(x.base_hash)
            used.add(x.base_hash)
            items.append({"table": key, "type": x.base_ctr_type, "prior_num": x.prior_num,
                          "prior_denom": x.prior_denom, "shift": x.shift, "scale": x.scale})
        projections.append({"cats": list(c.projection.transposed_cat_feature_indexes), "ctrs": items,
                            "bins": [[b.bin_index, int(b.check_value_equal), b.value]
                                     for b in c.projection.binarized_indexes]})
    tables = {}
    for h in used:
        t = ctrs.ctr_data.learn_ctrs[h]
        assert t.target_classes_count in (0, 2), t.target_classes_count
        tables[str(h)] = {"index": {str(k): v for k, v in t.index_hash_viewer.items()},
                          "total": list(t.ctr_total), "denominator": t.counter_denominator}
    return {**out, "leaves": [v[0] if isinstance(v, (list, tuple)) else v for v in m.leaf_values],
            "num_borders": [list(b) for b in m.float_feature_borders], "cat_hashes": dict(ns["cat_features_hashes"]),
            "one_hot": [[i, list(v)] for i, v in zip(m.one_hot_cat_feature_index, m.one_hot_hash_values)],
            "ctr_borders": [list(b) for b in m.ctr_feature_borders], "projections": projections, "tables": tables,
            "scale": m.scale, "bias": m.biases[0]}


def random_policies(vocab: dict[str, list[str]], n: int, seed: int = 42) -> list[dict]:
    """Случайные полисы по всему допустимому диапазону, в том числе за границами обучающих данных."""
    rng = np.random.default_rng(seed)
    hi = {**{k: v[1] for k, v in VALID_RANGES.items()}, "BonusMalus": 160, "VehPower": 16, "VehAge": 30}
    out = []
    for _ in range(n):
        p = {c: int(rng.integers(VALID_RANGES[c][0], hi[c] + 1)) for c in ("VehPower", "VehAge", "DrivAge", "BonusMalus")}
        p["Density"] = int(np.exp(rng.uniform(0, np.log(30000))))
        out.append({**p, **{c: str(rng.choice(vocab[c])) for c in CAT}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default="models")
    ap.add_argument("--n", type=int, default=5000, help="сколько случайных полисов сверить")
    a = ap.parse_args()
    from catboost import CatBoostRegressor, Pool

    d = Path(a.models)
    enc = PolicyEncoder.from_dir(d)
    out = d / "catboost_lite.json.gz"
    raw = json.dumps(convert(d / "catboost_freq.cbm", enc.cat_vocab), separators=(",", ":")).encode()
    out.write_bytes(gzip.compress(raw, 9, mtime=0))

    policies = random_policies(enc.cat_vocab, a.n)
    base = enc.base(policies)
    model = CatBoostRegressor()
    model.load_model(str(d / "catboost_freq.cbm"))
    rows = [[float(base[c][i]) for c in NUM] + [str(base[c][i]) for c in CAT] for i in range(a.n)]
    expected = model.predict(Pool(rows, cat_features=list(range(5, 9))), prediction_type="Exponent")
    diff = float(np.abs(np.log(CatBoostLite.load(out).predict(base)) - np.log(expected)).max())
    print(f"{out}: {out.stat().st_size / 1024:.0f} КБ, полисов {a.n}, макс. расхождение логарифма частоты {diff:.1e}")
    if diff > TOLERANCE:
        raise SystemExit("Расчёт не совпадает с catboost")
    ref = Path("tests/catboost_reference.json")
    ref.write_text(json.dumps([{"policy": p, "freq": float(f)} for p, f in zip(policies[:200], expected)],
                              ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
