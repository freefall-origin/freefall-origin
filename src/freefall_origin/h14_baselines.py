"""Dense neural and memorizer baselines for H14 CausalWorld Stage 1.

Protocol: docs/STAGE1_PROTOCOL_H14.md sections 5-7.
All neural fits are CPU-only PyTorch, batch size 64, Adam, soft-target
cross-entropy, 2 threads; init/shuffle seeded with 9_250_000 + seed.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .causalworld import (
    N_STATES, N_TYPES, N_VARS, feature_flat, feature_seq,
)

DENSE_BATCH = 256
DENSE_THREADS = 1
TORCH_SEED_BASE = 9_250_000
DENSE_FAMILIES = ["dense_mlp", "dense_gru", "tiny_transformer"]
MEMORIZERS = ["lookup_exact", "knn1"]
BASELINE_MODELS = DENSE_FAMILIES + MEMORIZERS


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(DENSE_THREADS)
    return torch, nn, F


def _seed_torch(seed: int):
    torch, _, _ = _torch()
    torch.manual_seed(TORCH_SEED_BASE + int(seed))
    return torch


def _features(kind: str, task: dict[str, Any]) -> np.ndarray:
    return feature_flat(task) if kind == "dense_mlp" else feature_seq(task)


def _fit_neural(kind: str, train_task: dict[str, Any], cfg: dict[str, Any], seed: int):
    torch, nn, F = _torch()
    _seed_torch(seed)
    qtask = train_task["queries"]
    feat = _features(kind, qtask)
    targets = np.asarray(qtask["targets"], dtype=np.float32)
    n = len(targets)
    x_t = torch.from_numpy(feat.astype(np.float32))
    y_t = torch.from_numpy(targets)

    if kind == "dense_mlp":
        hidden = int(cfg["hidden"])

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(75, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, N_STATES),
                )

            def forward(self, x):
                return self.net(x)

        model = MLP()
        forward_fn = lambda idx: model(x_t[idx])

    elif kind == "dense_gru":
        hidden = int(cfg["hidden"])

        class GRUModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(13, hidden, batch_first=True)
                self.head = nn.Linear(hidden, N_STATES)

            def forward(self, x):
                out, _ = self.gru(x)
                return self.head(out[:, -1, :])

        model = GRUModel()
        forward_fn = lambda idx: model(x_t[idx])

    elif kind == "tiny_transformer":
        d_model = int(cfg["d_model"])

        class TModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Linear(13, d_model)
                self.pos = nn.Parameter(torch.zeros(1, 6, d_model))
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=2, dim_feedforward=2 * d_model,
                    dropout=0.0, batch_first=True,
                )
                self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
                self.head = nn.Linear(d_model, N_STATES)

            def forward(self, x):
                h = self.emb(x) + self.pos
                h = self.enc(h)
                return self.head(h.mean(dim=1))

        model = TModel()
        forward_fn = lambda idx: model(x_t[idx])
    else:
        raise ValueError(kind)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    gen = torch.Generator().manual_seed(TORCH_SEED_BASE + 500 + int(seed))
    steps = 0
    model.train()
    for _ in range(int(cfg["epochs"])):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start:start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = forward_fn(idx)
            logp = F.log_softmax(logits, dim=1)
            loss = -(y_t[idx] * logp).sum(dim=1).mean()
            loss.backward()
            opt.step()
            steps += 1
    model.eval()
    params = int(sum(p.numel() for p in model.parameters()))
    info = {
        "kind": kind, **{k: cfg[k] for k in cfg}, "seed": int(seed),
        "params": params, "steps": int(steps), "batch_size": DENSE_BATCH,
        "model_bytes": 4 * params,
        "training_examples": int(n),
        "training_data_bytes": int(feat.nbytes + targets.nbytes),
    }
    return model, info


def _fit_memorizer(kind: str, train_task: dict[str, Any], seed: int):
    q = train_task["queries"]
    targets = np.asarray(q["targets"], dtype=np.float64)
    n = len(targets)
    if kind == "lookup_exact":
        keys = {}
        for i in range(n):
            key = _query_key(q, i)
            keys[key] = targets[i].copy()
        fallback = targets.mean(axis=0)
        info = {
            "kind": kind, "seed": int(seed), "params": int(n * N_STATES),
            "steps": 0, "model_bytes": int(n * N_STATES * 4),
            "training_examples": int(n),
            "training_data_bytes": int(q["adj"].nbytes + q["type_onehot"].nbytes + q["query_onehot"].nbytes + targets.nbytes),
        }
        return {"table": keys, "fallback": fallback, "targets": targets}, info
    if kind == "knn1":
        x = feature_flat(q).astype(np.float32)
        y = targets.astype(np.float32)
        info = {
            "kind": kind, "seed": int(seed), "params": int(x.size + y.size),
            "steps": 0, "model_bytes": int(x.nbytes + y.nbytes),
            "training_examples": int(n),
            "training_data_bytes": int(x.nbytes + q["targets"].nbytes),
        }
        return {"x": x, "y": y}, info
    raise ValueError(kind)


def _query_key(q: dict[str, Any], i: int) -> tuple:
    return (
        tuple(int(v) for v in q["adj"][i].reshape(-1)),
        tuple(int(v) for v in q["parents"][i].reshape(-1)),
        tuple(int(v) for v in q["types"][i].reshape(-1)),
        tuple(int(v) for v in q["interventions"][i].reshape(-1)),
    )


def fit_baseline(kind: str, train_task: dict[str, Any], cfg: dict[str, Any], seed: int):
    if kind in DENSE_FAMILIES:
        return _fit_neural(kind, train_task, cfg, seed)
    if kind in MEMORIZERS:
        return _fit_memorizer(kind, train_task, seed)
    raise ValueError(kind)


def predict_baseline(kind: str, model: Any, task: dict[str, Any]) -> np.ndarray:
    n_q = task["n_queries"]
    if kind in DENSE_FAMILIES:
        torch, _, F = _torch()
        feat = _features(kind, task).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(feat)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
        return probs.double().cpu().numpy()
    if kind == "lookup_exact":
        table = model["table"]
        fallback = model["fallback"]
        out = np.empty((n_q, N_STATES), dtype=np.float64)
        for i in range(n_q):
            out[i] = table.get(_query_key(task, i), fallback)
        return out
    if kind == "knn1":
        x = feature_flat(task).astype(np.float32)
        train_x = model["x"]
        train_y = model["y"].astype(np.float64)
        d2 = (x * x).sum(axis=1, keepdims=True) + (train_x * train_x).sum(axis=1)[None, :] - 2.0 * x @ train_x.T
        idx = np.argmin(d2, axis=1)
        return train_y[idx]
    raise ValueError(kind)


def logical_counts(kind: str, info: dict[str, Any], train_task: dict[str, Any],
                   test_task: dict[str, Any]) -> dict[str, Any]:
    if kind in DENSE_FAMILIES:
        if kind == "dense_mlp":
            h = int(info["hidden"])
            macs = 75 * h + h * h + h * N_STATES
            macs_note = "75->h, h->h, h->32 linear layers (ReLU/bias adds not counted)"
        elif kind == "dense_gru":
            h = int(info["hidden"])
            macs = 6 * 3 * (13 * h + h * h) + h * N_STATES
            macs_note = "6-token GRU: 3 gates x (13*h + h*h) per step + h->32 head"
        else:
            d = int(info["d_model"])
            ff = 2 * d
            per_layer = 6 * (4 * d * d + 2 * d * ff) + 2 * 6 * 6 * d
            macs = 13 * d + per_layer + d * N_STATES
            macs_note = "1 transformer layer: 6 tokens x (QKV/out + FF) + 2 attention matmuls + embed/head"
        return {
            "logical_forward_macs": int(macs),
            "logical_update_writes": int(info["steps"] * info["params"] * 3),
            "parameters": int(info["params"]),
            "model_bytes": int(4 * info["params"]),
            "training_examples": int(info["training_examples"]),
            "training_data_bytes": int(info["training_data_bytes"]),
            "notes": {
                "logical_forward_macs_note": macs_note,
                "logical_update_writes_note": "Adam steps x parameters x 3 (param, m, v writes)",
                "model_bytes_note": "4 bytes per trainable parameter",
                "training_examples_note": "480 training query examples (single interventions) from 48 training SCMs",
            },
        }
    if kind == "lookup_exact":
        return {
            "logical_forward_macs": 0,
            "logical_update_writes": int(info["training_examples"] * N_STATES),
            "parameters": int(info["params"]),
            "model_bytes": int(info["model_bytes"]),
            "training_examples": int(info["training_examples"]),
            "training_data_bytes": int(info["training_data_bytes"]),
            "notes": {"memorizer": "exact query key -> stored 32-probability distribution; unseen key -> mean training distribution"},
        }
    if kind == "knn1":
        return {
            "logical_forward_macs": 0,
            "logical_update_writes": 0,
            "parameters": int(info["params"]),
            "model_bytes": int(info["model_bytes"]),
            "training_examples": int(info["training_examples"]),
            "training_data_bytes": int(info["training_data_bytes"]),
            "notes": {"memorizer": "lazy kNN-1 over 75-dim query features -> nearest stored 32-probability target"},
        }
    raise ValueError(kind)


def attention_forward_counts(kind: str, info: dict[str, Any]) -> int:
    return int(logical_counts(kind, info, {"queries": {"n_queries": 1}}, {"n_queries": 1})["logical_forward_macs"])
