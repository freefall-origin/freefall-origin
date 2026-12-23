"""LCC v0.1 — Local Causal Circuit candidate for H14 Stage 1.

Protocol: docs/STAGE1_PROTOCOL_H14.md sections 4-7.
Learns local conditional tables per mechanism type from observational samples,
then answers interventional queries by vectorized truncated factorization.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .causalworld import (
    BASE_GEN_SAMPLES, N_STATES, N_TYPES, N_VARS, STATE_BITS, TYPE_NAMES,
)

USED_CELLS = [
    (0, 0), (1, 0),
    (2, 0), (2, 2), (3, 0), (3, 2),
] + [(t, pc) for t in (4, 5, 6, 7) for pc in range(4)]

_BITS_EXT = np.concatenate(
    [STATE_BITS, np.zeros((N_STATES, 1), dtype=np.int8)], axis=1
)


def fit_lcc(train_task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    samples = train_task["samples"]          # (G, M, N) uint8
    scm_parents = train_task["scm_parents"]  # (G, N, 2) int
    scm_types = train_task["scm_types"]      # (G, N) int
    n_g, m, _ = samples.shape
    counts = np.zeros((N_TYPES, 4), dtype=np.float64)
    counts1 = np.zeros((N_TYPES, 4), dtype=np.float64)
    increments = 0

    for g in range(n_g):
        for i in range(N_VARS):
            t = int(scm_types[g, i])
            p0 = int(scm_parents[g, i, 0])
            p1 = int(scm_parents[g, i, 1])
            left = samples[g, :, p0].astype(np.int64) if p0 < N_VARS else np.zeros(m, dtype=np.int64)
            right = samples[g, :, p1].astype(np.int64) if p1 < N_VARS else np.zeros(m, dtype=np.int64)
            pc = 2 * left + right
            counts[t] += np.bincount(pc, minlength=4)
            counts1[t] += np.bincount(pc, weights=samples[g, :, i].astype(np.float64), minlength=4)
            increments += m

    prob = (counts1 + 1.0) / (counts + 2.0)  # Laplace alpha = 1
    padded = np.full((N_TYPES, 4), 0.5, dtype=np.float64)
    flat = np.zeros(len(USED_CELLS), dtype=np.float64)
    for k, (t, pc) in enumerate(USED_CELLS):
        padded[t, pc] = prob[t, pc]
        flat[k] = prob[t, pc]

    info = {
        "count_increments": int(increments),
        "table_writes": int(len(USED_CELLS)),
        "logical_update_writes": int(increments + len(USED_CELLS)),
        "parameters": int(len(USED_CELLS)),
        "model_bytes": int(flat.nbytes),  # 22 float64 = 176 bytes
        "training_examples": int(n_g * m),
        "training_data_bytes": int(samples.nbytes + scm_parents.nbytes + scm_types.nbytes),
        "used_cells": {TYPE_NAMES[t]: int(round(prob[t, pc] * 1e6)) / 1e6 for t, pc in USED_CELLS},
    }
    model = {"tables": padded, "flat": flat, "counts": counts, "counts1": counts1, "fit_info": info}
    return model, info


def predict_lcc(model: dict[str, Any], task: dict[str, Any]) -> np.ndarray:
    """Return full 32-state predicted distributions for all queries, shape (Q, 32)."""
    tables = model["tables"]
    parents = task["parents"]
    types = task["types"]
    inv = task["interventions"]
    n_q = len(types)
    q = np.ones((n_q, N_STATES), dtype=np.float64)
    rows = np.arange(n_q)[:, None]
    bits = STATE_BITS
    for i in range(N_VARS):
        tq = tables[types[:, i]]
        left = _BITS_EXT[:, parents[:, i, 0]].T
        right = _BITS_EXT[:, parents[:, i, 1]].T
        pc = 2 * left + right
        p1v = tq[rows, pc]
        b = bits[None, :, i]
        factor = np.where(b == 1, p1v, 1.0 - p1v)
        iv = inv[:, i]
        mask = iv >= 0
        if np.any(mask):
            factor[mask] = (b == iv[mask, None]).astype(np.float64)
        q *= factor
    total = q.sum(axis=1, keepdims=True)
    q = q / np.maximum(total, 1e-300)
    return q


def dist_metrics(pred: np.ndarray, targets: np.ndarray, tol: float = 0.05) -> dict[str, float]:
    tv = 0.5 * np.abs(pred - targets).sum(axis=1)
    return {
        "dist_acc": float((tv <= tol).mean()),
        "mean_tv": float(tv.mean()),
        "max_tv": float(tv.max()),
    }


def validity_rate(q: np.ndarray, targets: np.ndarray, seed: int, k: int = 64,
                  threshold: float = 0.01) -> float:
    rng = np.random.default_rng(BASE_GEN_SAMPLES + int(seed))
    n_q = q.shape[0]
    u = rng.random((n_q, k))
    cdf = np.cumsum(q, axis=1)
    idx = np.minimum((cdf[:, None, :] < u[:, :, None]).sum(axis=2), N_STATES - 1)
    valid = targets[np.arange(n_q)[:, None], idx] >= threshold
    return float(valid.mean())


def _pooled_marginals(model: dict[str, Any]) -> np.ndarray:
    counts = model["counts"]
    counts1 = model["counts1"]
    m = np.zeros(N_TYPES, dtype=np.float64)
    for t in range(N_TYPES):
        tot = float(counts[t].sum())
        m[t] = float(counts1[t].sum() / tot) if tot > 0 else 0.5
    return m


def composition_off_predict(model: dict[str, Any], task: dict[str, Any]) -> np.ndarray:
    """Ablation: ignore edges; each node is an independent Bernoulli(marginal(type))."""
    marg = _pooled_marginals(model)
    types = task["types"]
    inv = task["interventions"]
    n_q = len(types)
    q = np.ones((n_q, N_STATES), dtype=np.float64)
    bits = STATE_BITS
    for i in range(N_VARS):
        p1v = marg[types[:, i]][:, None]
        b = bits[None, :, i]
        factor = np.where(b == 1, p1v, 1.0 - p1v)
        iv = inv[:, i]
        mask = iv >= 0
        if np.any(mask):
            factor[mask] = (b == iv[mask, None]).astype(np.float64)
        q *= factor
    total = q.sum(axis=1, keepdims=True)
    return q / np.maximum(total, 1e-300)


def conditioning_predict(model: dict[str, Any], task: dict[str, Any]) -> np.ndarray:
    """Ablation: replace do-surgery with observational conditioning P(V | X_j=v)."""
    n_q = task["n_queries"]
    obs_task = dict(task)
    obs_task["interventions"] = np.full_like(task["interventions"], -1)
    q_obs = predict_lcc(model, obs_task)
    out = np.zeros_like(q_obs)
    for qi in range(n_q):
        iv = task["interventions"][qi]
        js = np.flatnonzero(iv >= 0)
        if len(js) == 0:
            out[qi] = q_obs[qi]
            continue
        mask = np.ones(N_STATES, dtype=bool)
        for j in js:
            mask &= (STATE_BITS[:, int(j)] == int(iv[int(j)]))
        cond = q_obs[qi] * mask
        s = cond.sum()
        out[qi] = cond / s if s > 1e-300 else q_obs[qi]
    return out


def unit_deletion_ablation(model: dict[str, Any], task: dict[str, Any],
                           tol: float = 0.05) -> dict[str, Any]:
    full = predict_lcc(model, task)
    full_m = dist_metrics(full, task["targets"], tol)
    drops = {}
    for t, name in enumerate(TYPE_NAMES):
        tables2 = model["tables"].copy()
        tables2[t, :] = 0.5
        m2 = dict(model, tables=tables2)
        met = dist_metrics(predict_lcc(m2, task), task["targets"], tol)
        drops[name] = float(full_m["dist_acc"] - met["dist_acc"])
    vals = list(drops.values())
    return {
        "full": full_m, "per_type_drop": drops,
        "mean_drop": float(np.mean(vals)),
        "n_types_drop_ge_0.10": int(sum(v >= 0.10 for v in vals)),
    }


def composition_off_ablation(model: dict[str, Any], task: dict[str, Any],
                             tol: float = 0.05) -> dict[str, Any]:
    full_m = dist_metrics(predict_lcc(model, task), task["targets"], tol)
    abl_m = dist_metrics(composition_off_predict(model, task), task["targets"], tol)
    return {
        "full": full_m, "ablated": abl_m,
        "dist_acc_drop": float(full_m["dist_acc"] - abl_m["dist_acc"]),
        "mean_tv_increase": float(abl_m["mean_tv"] - full_m["mean_tv"]),
    }


def conditioning_ablation(model: dict[str, Any], task: dict[str, Any],
                          tol: float = 0.05) -> dict[str, Any]:
    full_m = dist_metrics(predict_lcc(model, task), task["targets"], tol)
    cond_m = dist_metrics(conditioning_predict(model, task), task["targets"], tol)
    return {
        "full": full_m, "conditioning": cond_m,
        "dist_acc_drop": float(full_m["dist_acc"] - cond_m["dist_acc"]),
        "mean_tv_increase": float(cond_m["mean_tv"] - full_m["mean_tv"]),
    }


def resource_counts(model: dict[str, Any]) -> dict[str, Any]:
    info = model["fit_info"]
    return {
        "logical_forward_macs": 0,
        "logical_update_writes": int(info["logical_update_writes"]),
        "parameters": int(info["parameters"]),
        "model_bytes": int(info["model_bytes"]),
        "training_examples": int(info["training_examples"]),
        "training_data_bytes": int(info["training_data_bytes"]),
        "notes": {
            "logical_forward_macs_note": "0 dense MACs; table lookups and 32-state factorization only",
            "logical_update_writes_note": "count increments (48 x 5 x 4000 = 960,000) + 22 final table writes",
            "model_bytes_note": "22 float64 probability scalars = 176 bytes",
            "training_examples_note": "48 training SCMs x 4,000 observational samples (input only; no query labels)",
        },
    }
