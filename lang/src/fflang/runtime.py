"""FFL v0.1 runtime primitives (NumPy backend).

Generated modules import these functions. Every primitive is deliberately small
and shape-explicit so the compiler's static shapes and runtime behaviour agree.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "phase_kernel",
    "field_recall",
    "wta_logits",
    "matmul",
    "transpose",
    "cos",
    "relu",
    "mean",
    "sum",
    "argmax",
]


def phase_kernel(seed, B, T, D):
    """Synthesize W[t,q,j] = mean_b cos(theta[b,t,j] - theta[b,q,j]) float32.

    theta ~ Uniform(0, 2*pi) with np.random.default_rng(int(seed)),
    shape (B, T, D). This matches the Stage 2 RHEM-F construction when the
    caller passes the seed already offset by the protocol seed base.
    """
    rng = np.random.default_rng(int(seed))
    b, t, d = int(B), int(T), int(D)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=(b, t, d)).astype(np.float32)
    w = np.zeros((t, t, d), dtype=np.float32)
    for k in range(b):
        diff = theta[k][:, None, :] - theta[k][None, :, :]
        w += np.cos(diff).astype(np.float32)
    w /= float(b)
    return np.ascontiguousarray(w)


def field_recall(W, events, query):
    """Phase-interference field recall: field_j = sum_t W[t,q,j] * x_t[j]."""
    ev = np.asarray(events, dtype=np.float32)
    qu = np.asarray(query, dtype=np.float32)
    n, t_slots, d = ev.shape
    if W.shape != (t_slots, t_slots, d):
        raise ValueError(f"W shape {W.shape} does not match events {(t_slots, t_slots, d)}")
    if qu.shape != (n, t_slots):
        raise ValueError(f"query shape {qu.shape} does not match {(n, t_slots)}")
    q = qu.argmax(axis=1).astype(np.int64)
    wq = np.moveaxis(W[:, q, :], 1, 0)  # (n, T_t, D)
    field = np.einsum("ntd,ntd->nd", wq, ev)
    return np.asarray(field, dtype=np.float32)


def wta_logits(scores, codebook, gain=16.0, offset=8.0):
    """Winner-take-all cleanup with hard spike logits gain*C[pred] - offset."""
    sc = np.asarray(scores, dtype=np.float32)
    c = np.asarray(codebook, dtype=np.float32)
    pred = sc.argmax(axis=1)
    return (c[pred] * np.float32(gain) - np.float32(offset)).astype(np.float32)


def matmul(a, b):
    return np.asarray(np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32), dtype=np.float32)


def transpose(a):
    return np.ascontiguousarray(np.swapaxes(np.asarray(a, dtype=np.float32), -1, -2))


def cos(x):
    return np.cos(np.asarray(x, dtype=np.float32)).astype(np.float32)


def relu(x):
    return np.maximum(np.asarray(x, dtype=np.float32), np.float32(0.0)).astype(np.float32)


def mean(x, axis):
    return np.mean(np.asarray(x, dtype=np.float32), axis=int(axis), dtype=np.float32).astype(np.float32)


def sum(x, axis):
    return np.sum(np.asarray(x, dtype=np.float32), axis=int(axis), dtype=np.float32).astype(np.float32)


def argmax(x, axis):
    return np.argmax(np.asarray(x, dtype=np.float32), axis=int(axis)).astype(np.int64)
