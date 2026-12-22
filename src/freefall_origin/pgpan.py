"""PG-PAN minimal model: event-gated local predictive association.

State is a sparse binary event vector x. A dense linear predictive matrix W maps
active input events to D output logits. The only state carried across samples is
(W, b); memory and computation share this matrix.

Local learning rule for sample (x, y):
    z = W x + b;  p = sigmoid(z);  e = y - p
    update row i only if |e_i| > theta:
        W_i <- W_i + eta * e_i * x^T ;  b_i <- b_i + eta * e_i
This is the gradient of per-output logistic loss, computed with no backward pass
through a deep graph and no global error transport.
"""
from __future__ import annotations

import time
import numpy as np

from .metrics import bce_from_logits, binary_metrics


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def init_params(D: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((D, D), dtype=np.float32), np.zeros(D, dtype=np.float32)


def run_local_delta(
    X: np.ndarray,
    Y: np.ndarray,
    D: int | None = None,
    eta: float = 0.05,
    theta: float = 0.05,
    W: np.ndarray | None = None,
    b: np.ndarray | None = None,
    block_size: int | None = None,
) -> dict:
    """One online pass of the local predictive delta rule.

    If block_size is given, block-level metrics are computed from predictions made
    *before* each sample's update (prequential/online evaluation).
    """
    if X.ndim != 2 or Y.ndim != 2 or X.shape != Y.shape:
        raise ValueError("X and Y must be same-shaped 2-D arrays")
    n, D_in = X.shape
    if D is None:
        D = D_in
    if D != D_in:
        raise ValueError("D must equal input dimension")
    if W is None or b is None:
        W, b = init_params(D)
    else:
        W = W.copy()
        b = b.copy()

    t0 = time.perf_counter()
    totals = {
        "samples": 0,
        "active_bits": 0,
        "forward_macs": 0,          # only active input columns are touched
        "dense_forward_macs_eq": 0,  # D^2 per sample equivalent
        "output_evals": 0,          # all D output units are still evaluated
        "error_rows": 0,            # rows that pass the gate and update
        "edge_updates": 0,          # synaptic writes (updated rows x active inputs)
        "dense_edge_updates_eq": 0,  # D^2 per sample equivalent
        "gate_updates": 0,          # bias writes
    }
    blocks: list[dict] = []

    def process_block(start: int, end: int) -> None:
        xb = X[start:end]
        yb = Y[start:end]
        m = end - start
        z_pre = np.empty((m, D), dtype=np.float32)
        rows_block = 0
        edges_block = 0
        act_block = 0
        abs_err_sum = 0.0
        for j, (x, y) in enumerate(zip(xb, yb)):
            act = np.flatnonzero(x)
            k = len(act)
            z = W[:, act].sum(axis=1) + b
            z_pre[j] = z
            p = sigmoid(z)
            e = y - p
            if theta <= 0.0:
                er = np.arange(D)
            else:
                er = np.flatnonzero(np.abs(e) > theta)
            abs_err_sum += float(np.abs(e).mean())
            if len(er):
                # local error-correcting update on touched (row, active column) pairs
                W[np.ix_(er, act)] += (eta * e[er, None]) * x[act][None, :]
                b[er] += eta * e[er]
            rows_block += len(er)
            edges_block += len(er) * k
            act_block += k
            totals["output_evals"] += D

        totals["samples"] += m
        totals["active_bits"] += act_block
        totals["forward_macs"] += act_block * D
        totals["dense_forward_macs_eq"] += m * D * D
        totals["error_rows"] += rows_block
        totals["edge_updates"] += edges_block
        totals["dense_edge_updates_eq"] += m * D * D
        totals["gate_updates"] += rows_block

        if block_size is not None:
            bm = binary_metrics(z_pre, yb)
            bm.update({
                "start": start,
                "end": end,
                "bce": bce_from_logits(z_pre, yb),
                "mean_abs_error": abs_err_sum / m,
                "error_rows": rows_block,
                "edge_updates": edges_block,
                "active_bits": act_block,
                "error_rows_per_sample": rows_block / m,
                "edge_updates_per_sample": edges_block / m,
            })
            blocks.append(bm)

    if block_size is None:
        process_block(0, n)
    else:
        for start in range(0, n, block_size):
            process_block(start, min(start + block_size, n))
    totals["wall_seconds"] = float(time.perf_counter() - t0)
    totals["params"] = int(W.size + b.size)
    return {"W": W, "b": b, "totals": totals, "blocks": blocks}


def predict_logits(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Event-sparse forward pass over a batch: only active columns are summed."""
    out = np.empty((len(X), len(b)), dtype=np.float32)
    for i, x in enumerate(X):
        act = np.flatnonzero(x)
        out[i] = W[:, act].sum(axis=1) + b
    return out


def evaluate_params(X: np.ndarray, Y: np.ndarray, W: np.ndarray, b: np.ndarray) -> dict:
    t0 = time.perf_counter()
    z = predict_logits(X, W, b)
    out = binary_metrics(z, Y)
    out["bce"] = bce_from_logits(z, Y)
    out["wall_seconds"] = float(time.perf_counter() - t0)
    # dense-equivalent operation counts for this evaluation
    act = int(X.sum())
    out["n_samples"] = int(len(X))
    out["active_bits_mean"] = float(X.sum(axis=1).mean())
    out["forward_macs"] = int(act * len(b))
    out["dense_forward_macs_eq"] = int(len(X) * len(b) ** 2)
    return out
