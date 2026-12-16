"""Нейросетевые модели частоты убытков.

Обе модели возвращают η — логарифм ожидаемой частоты убытков в год.
Ожидаемое число убытков полиса: μ = exp(η) · экспозиция.

FrequencyNet в двух режимах:
    MLP  (E2): η = MLP(числовые признаки, эмбеддинги категорий);
    CANN (E3): η = η_GLM + MLP(...) — сеть учит поправку к тарифной формуле.
               Выходной слой поправки инициализирован нулями, поэтому
               до обучения CANN в точности совпадает с GLM.

Числовые признаки подаются одним из способов (num_enc):
    std  — одно стандартизованное число на признак (как в E2–E4);
    ple  — piecewise-linear encoding: число раскладывается по интервалам
           (границы — квантили train), затем Linear + ReLU даёт «эмбеддинг числа»;
    both — оба способа сразу (E5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn


@dataclass
class NetConfig:
    n_num: int
    cat_cardinalities: list[int]
    emb_dim: int = 4                # 0 — one-hot кодирование вместо обучаемых эмбеддингов
    hidden: list[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.0
    cann: bool = False
    n_glm: int = 0                  # число столбцов матрицы GLM (для CANN)
    glm_trainable: bool = False     # дообучать ли коэффициенты GLM внутри CANN
    num_enc: str = "std"            # std | ple | both — как подаются числовые признаки
    ple_dim: int = 8                # размерность «эмбеддинга числа» для PLE
    ple_edges: list[list[float]] = field(default_factory=list)  # границы интервалов по каждому числовому признаку

    def to_dict(self) -> dict:
        return asdict(self)


def ple_edges(x_num: np.ndarray, bins: int) -> list[list[float]]:
    """Границы интервалов PLE: квантили train (в каждом интервале примерно поровну полисов).
    У дискретных признаков совпадающие квантили схлопываются, поэтому интервалов может быть меньше."""
    return [np.unique(np.quantile(x_num[:, j], np.linspace(0, 1, bins + 1))).tolist() for j in range(x_num.shape[1])]


class PLE(nn.Module):
    """Piecewise-linear encoding одного числового признака.

    Значение x → вектор долей заполнения интервалов: интервалы левее x = 1, интервал с x — доля (0…1),
    правее — 0. Затем Linear + ReLU сжимает его до ple_dim чисел — обучаемое представление числа,
    с которым сети легче строить ступеньки и изломы (например, резкий рост риска после BM 100).
    """

    def __init__(self, edges: list[float], out_dim: int):
        super().__init__()
        e = torch.tensor(edges, dtype=torch.float32)
        self.register_buffer("lo", e[:-1])
        self.register_buffer("width", (e[1:] - e[:-1]).clamp_min(1e-6))
        self.proj = nn.Sequential(nn.Linear(len(edges) - 1, out_dim), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(((x.unsqueeze(1) - self.lo) / self.width).clamp(0.0, 1.0))


class FrequencyNet(nn.Module):
    def __init__(self, cfg: NetConfig, init_log_freq: float = 0.0, glm_params: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg

        self.embeddings = nn.ModuleList()
        emb_total = 0
        for card in cfg.cat_cardinalities:
            if cfg.emb_dim == 0:
                emb = nn.Embedding(card, card)               # one-hot: единичная матрица, не обучается
                emb.weight.data.copy_(torch.eye(card))
                emb.weight.requires_grad_(False)
                emb_total += card
            else:
                dim = max(1, min(cfg.emb_dim, card - 1))
                emb = nn.Embedding(card, dim)
                emb_total += dim
            self.embeddings.append(emb)

        self.use_raw = cfg.num_enc in ("std", "both")
        self.ple = None
        width = (cfg.n_num if self.use_raw else 0) + emb_total
        if cfg.num_enc in ("ple", "both"):
            if len(cfg.ple_edges) != cfg.n_num:
                raise ValueError("Для PLE нужны границы интервалов по каждому числовому признаку")
            self.ple = nn.ModuleList([PLE(e, cfg.ple_dim) for e in cfg.ple_edges])
            width += cfg.n_num * cfg.ple_dim

        layers: list[nn.Module] = []
        for h in cfg.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

        if cfg.cann:
            if glm_params is None or cfg.n_glm != len(glm_params):
                raise ValueError("Для CANN нужны коэффициенты GLM размерности n_glm")
            self.glm = nn.Linear(cfg.n_glm, 1, bias=False)
            self.glm.weight.data.copy_(glm_params.view(1, -1))
            self.glm.weight.requires_grad_(cfg.glm_trainable)
            nn.init.zeros_(self.head.weight)                # старт: η = η_GLM
            nn.init.zeros_(self.head.bias)
        else:
            self.glm = None
            nn.init.constant_(self.head.bias, init_log_freq)  # старт: средняя частота портфеля

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, x_glm: torch.Tensor) -> torch.Tensor:
        parts = [x_num] if self.use_raw else []
        parts += [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        if self.ple is not None:
            parts += [m(x_num[:, j]) for j, m in enumerate(self.ple)]
        eta = self.head(self.body(torch.cat(parts, dim=1))).squeeze(-1)
        if self.glm is not None:
            eta = eta + self.glm(x_glm).squeeze(-1)
        return eta


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class EnsembleNet(nn.Module):
    """Усреднение прогнозов частоты нескольких сетей (одна архитектура, разные seed).

    η_ens = log( (1/K) · Σ exp(η_k) ) — логарифм средней частоты.
    """

    def __init__(self, members: list[FrequencyNet]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, x_glm: torch.Tensor) -> torch.Tensor:
        etas = torch.stack([m(x_num, x_cat, x_glm) for m in self.members], dim=0)
        return torch.logsumexp(etas, dim=0) - torch.log(torch.tensor(float(len(self.members))))
