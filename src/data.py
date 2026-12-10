"""Загрузка, очистка и разбиение набора freMTPL2.

Источник: OpenML, наборы 41214 (freMTPL2freq — полисы) и 41215 (freMTPL2sev — суммы
убытков); исходно — R-пакет CASdatasets (C. Dutang, A. Charpentier).

Запуск:
    python -m src.data --config configs/data.yaml

Результат:
    data/processed/freMTPL2.parquet  — очищенная таблица с колонкой split (train/val/test)
    data/processed/meta.json         — версия данных, дата загрузки, статистика очистки и выборок
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve, set_seed

OPENML_FREQ_ID = 41214
OPENML_SEV_ID = 41215

NUM_FEATURES = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CAT_FEATURES = ["Area", "VehBrand", "VehGas", "Region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- загрузка
def _fetch_openml(data_id: int, cache_dir: Path) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto", data_home=str(cache_dir))
    return bunch.frame if bunch.frame is not None else bunch.data


def download(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Скачивает freMTPL2freq и freMTPL2sev (один раз) и кэширует их в parquet."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    freq_path, sev_path = raw_dir / "freMTPL2freq.parquet", raw_dir / "freMTPL2sev.parquet"
    if not freq_path.exists():
        _fetch_openml(OPENML_FREQ_ID, raw_dir / "openml").to_parquet(freq_path, index=False)
    if not sev_path.exists():
        _fetch_openml(OPENML_SEV_ID, raw_dir / "openml").to_parquet(sev_path, index=False)
    return pd.read_parquet(freq_path), pd.read_parquet(sev_path)


# --------------------------------------------------------------------------- очистка
def clean(
    freq: pd.DataFrame,
    sev: pd.DataFrame,
    claimnb_max: int = 4,
    exposure_max: float = 1.0,
    drop_claims_without_amount: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Объединяет полисы с суммами убытков и исправляет явные ошибки данных.

    Возвращает таблицу (одна строка — один полис) и счётчики исправлений.
    Колонки результата: IDpol, признаки FEATURES, Exposure, ClaimNb,
    ClaimAmount (сумма убытков по полису), NSev (число записей об убытках).
    """
    df = freq.copy()
    df["IDpol"] = df["IDpol"].astype(np.int64)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(str).str.strip("'\" ")
    for col in NUM_FEATURES:
        df[col] = pd.to_numeric(df[col])
    df["Exposure"] = df["Exposure"].astype(float)
    df["ClaimNb"] = df["ClaimNb"].astype(np.int64)

    sev = sev.copy()
    sev["IDpol"] = sev["IDpol"].astype(np.int64)
    agg = sev.groupby("IDpol")["ClaimAmount"].agg(ClaimAmount="sum", NSev="count")

    stats: dict[str, int] = {
        "rows_raw": len(df),
        "duplicate_idpol": int(df["IDpol"].duplicated().sum()),
        "sev_records": len(sev),
        "sev_policies_not_in_freq": int((~agg.index.isin(df["IDpol"])).sum()),
    }
    df = df.drop_duplicates("IDpol")
    df = df.join(agg, on="IDpol")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0).astype(float)
    df["NSev"] = df["NSev"].fillna(0).astype(np.int64)

    stats["claimnb_above_max"] = int((df["ClaimNb"] > claimnb_max).sum())
    df["ClaimNb"] = df["ClaimNb"].clip(upper=claimnb_max)

    stats["exposure_above_max"] = int((df["Exposure"] > exposure_max).sum())
    df["Exposure"] = df["Exposure"].clip(upper=exposure_max)

    stats["amount_without_claimnb"] = int(((df["ClaimNb"] == 0) & (df["ClaimAmount"] > 0)).sum())
    no_amount = (df["ClaimNb"] > 0) & (df["ClaimAmount"] <= 0)
    stats["claims_without_amount"] = int(no_amount.sum())
    if drop_claims_without_amount:
        df.loc[no_amount, "ClaimNb"] = 0

    stats["rows_clean"] = len(df)
    cols = ["IDpol", *FEATURES, "Exposure", "ClaimNb", "ClaimAmount", "NSev"]
    return df[cols].reset_index(drop=True), stats


# --------------------------------------------------------------------------- разбиение
def group_ids(df: pd.DataFrame) -> pd.Series:
    """Идентификатор группы: полисы с полностью совпадающими признаками.

    В freMTPL2 один страхователь может встречаться несколькими строками (разные
    периоды наблюдения). Такие строки должны целиком попадать в одну выборку,
    иначе модель увидит на тесте «знакомого» клиента — это утечка.
    """
    return pd.util.hash_pandas_object(df[FEATURES], index=False).astype("uint64")


def split_by_groups(
    df: pd.DataFrame, train: float, val: float, test: float, seed: int
) -> pd.Series:
    """Случайное разбиение групп на train/val/test в заданных долях."""
    if not np.isclose(train + val + test, 1.0):
        raise ValueError("Доли train/val/test должны давать в сумме 1")
    groups = group_ids(df)
    uniq = groups.unique()
    u = np.random.default_rng(seed).random(len(uniq))
    labels = np.where(u < train, "train", np.where(u < train + val, "val", "test"))
    mapping = pd.Series(labels, index=uniq)
    return pd.Series(groups.map(mapping).to_numpy(), index=df.index, name="split")


def split_summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Сводка по выборкам: объём, экспозиция, число убытков, частота."""
    out = {}
    for name in SPLITS:
        part = df[df["split"] == name]
        exposure = float(part["Exposure"].sum())
        claims = int(part["ClaimNb"].sum())
        out[name] = {
            "rows": len(part),
            "share": round(len(part) / len(df), 4),
            "exposure": round(exposure, 1),
            "claims": claims,
            "frequency": round(claims / exposure, 5) if exposure else 0.0,
            "policies_with_claims": int((part["ClaimNb"] > 0).sum()),
        }
    return out


# --------------------------------------------------------------------------- пайплайн
def prepare(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Полный цикл: загрузка → очистка → разбиение → сохранение."""
    set_seed(cfg["seed"])
    freq, sev = download(resolve(cfg["raw_dir"]))
    df, stats = clean(freq, sev, **cfg["clean"])
    df["split"] = split_by_groups(df, **cfg["split"], seed=cfg["seed"])

    groups = group_ids(df)
    leaked = groups.groupby(df["split"].to_numpy()).apply(set)
    overlap = sum(len(leaked[a] & leaked[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")])

    meta = {
        "source": {
            "name": "freMTPL2 (French Motor Third-Party Liability)",
            "openml_ids": {"freq": OPENML_FREQ_ID, "sev": OPENML_SEV_ID},
            "origin": "CASdatasets, C. Dutang & A. Charpentier",
            "license_openml": "CC0",
        },
        "prepared_on": date.today().isoformat(),
        "seed": cfg["seed"],
        "clean": {**cfg["clean"], **stats},
        "groups": {
            "n_groups": int(groups.nunique()),
            "rows_in_multi_row_groups": int(groups.duplicated(keep=False).sum()),
            "max_group_size": int(groups.value_counts().max()),
            "groups_shared_between_splits": int(overlap),
        },
        "splits": split_summary(df),
    }

    out_dir = resolve(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "freMTPL2.parquet", index=False)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return df, meta


def load_processed(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Читает подготовленные данные; если их нет — готовит."""
    out_dir = resolve(cfg["processed_dir"])
    data_path, meta_path = out_dir / "freMTPL2.parquet", out_dir / "meta.json"
    if not (data_path.exists() and meta_path.exists()):
        return prepare(cfg)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return pd.read_parquet(data_path), meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка данных freMTPL2")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    _, meta = prepare(load_config(args.config))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
