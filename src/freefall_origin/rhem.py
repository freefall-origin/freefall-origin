"""H08 RHEM Stage 1 prototype: resonant holographic event memory.

Physics/math-inspired fixed phase-interference memory with sparse
winner-take-all readout. No backpropagation, no training scenes, no fitted
weights.

Mechanism (docs/STAGE1_PROTOCOL_H08.md):
  B independent phase banks theta[b, t, j] ~ Uniform(0, 2*pi) over
  positions t and sparse-code dimensions j.
  W[t, q, j] = (1/B) sum_b cos(theta[b, t, j] - theta[b, q, j]).
  Field recall for query q: u_j(q) = sum_t W[t, q, j] * x_t[j].
  Cleanup tensor: K[t, q, s, c] = sum_j W[t, q, j] * C[s, j] * C[c, j].

On PREC-1 every event is an exact 4-of-64 codeword, so inference decodes the
event symbol by packed uint64 key lookup, sums K over the L positions, and
emits hard winner-take-all spike logits (+/- 8). This is a screening
prototype for a synthetic task, not a general reasoning system.
"""
from __future__ import annotations

import numpy as np

B = 4
PHASE_SEED_BASE = 9_080_000
SPIKE_GAIN = 16.0
SPIKE_OFFSET = 8.0


def _pack_bits(bits: np.ndarray) -> np.ndarray:
    """Pack last-axis bits (length 64) into uint64 keys, shape (...)."""
    arr = np.ascontiguousarray(bits, dtype=np.uint8)
    if arr.shape[-1] % 64 != 0:
        raise ValueError("RHEM exact decode expects 64-bit codewords")
    packed = np.packbits(arr, axis=-1)
    return packed.view(np.uint64).reshape(arr.shape[:-1])


def fit_rhem(task: dict, seed: int, *, b: int = B) -> dict:
    """Build fixed phase-cleanup memory from the task codebook (no train split)."""
    c = np.ascontiguousarray(task["codewords"], dtype=np.float32)
    n_sym, d = c.shape
    if d != 64:
        raise ValueError("RHEM prototype expects D=64")
    l_steps = int(task["train"]["events"].shape[1])
    rng = np.random.default_rng(PHASE_SEED_BASE + int(seed))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=(int(b), l_steps, d)).astype(np.float32)
    w = np.zeros((l_steps, l_steps, d), dtype=np.float32)
    for k in range(int(b)):
        w += np.cos(theta[k][:, None, :] - theta[k][None, :, :]).astype(np.float32)
    w /= float(b)
    k_tensor = np.einsum("tqj,sj,cj->tqsc", w, c, c, optimize=True).astype(np.float32)
    k2 = np.ascontiguousarray(k_tensor.reshape(l_steps, l_steps * n_sym, n_sym))
    keys = _pack_bits((c > 0.5).astype(np.uint8))
    order = np.argsort(keys)
    return {
        "C": c,
        "K2": k2,
        "keys": keys[order],
        "syms": order.astype(np.int64),
        "gain": np.float32(SPIKE_GAIN),
        "offset": np.float32(SPIKE_OFFSET),
    }


def predict_rhem(model: dict, events: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Infer hard winner-take-all spike logits from raw PREC-1 events and query."""
    ev = np.asarray(events, dtype=np.float32)
    qu = np.asarray(query, dtype=np.float32)
    n, l_steps, d = ev.shape
    q = qu.argmax(axis=1).astype(np.int64)
    keys = _pack_bits(ev.reshape(-1, d))
    idx = np.searchsorted(model["keys"], keys)
    if np.any(idx >= len(model["keys"])):
        raise ValueError("event is not an exact codeword in the RHEM codebook")
    if np.any(model["keys"][idx] != keys):
        raise ValueError("event is not an exact codeword in the RHEM codebook")
    syms = model["syms"][idx].reshape(n, l_steps)
    c = model["C"]
    n_sym = c.shape[0]
    qs = q * n_sym
    k2 = model["K2"]
    scores = k2[0][qs + syms[:, 0]].copy()
    for t in range(1, l_steps):
        scores += k2[t][qs + syms[:, t]]
    pred = scores.argmax(axis=1)
    return c[pred] * model["gain"] - model["offset"]


def rhem_resource_counts(model: dict, task: dict) -> dict:
    """Logical accounting and stored bytes for RHEM (zero fitted weights)."""
    c = model["C"]
    k2 = model["K2"]
    n_sym, d = c.shape
    l_steps = k2.shape[0]
    n_test = len(task["test"]["events"])
    params = int(c.size + k2.size)
    model_bytes = int(c.nbytes + k2.nbytes)
    lookups_per_sample = int(l_steps * n_sym + n_sym + d)
    return {
        "logical_forward_macs": 0,
        "logical_update_writes": 0,
        "parameters": params,
        "model_bytes": model_bytes,
        "training_examples": 0,
        "training_data_bytes": 0,
        "notes": {
            "fitted_weights": 0,
            "phase_banks": int(B),
            "fit_synthesis_cosines": int(B * l_steps * l_steps * d),
            "stored_tables": "C float32 (12x64) + K2 float32 (L x (L*C) x C); W/theta not stored",
            "parameters": "stored float32 table values (C 768 + K 2304); zero fitted weights",
            "model_bytes": "actual float32 bytes: C 3072 + K2 9216 = 12288",
            "training_data_used": "none (task codebook only)",
            "inference_lookup_ops_per_sample": lookups_per_sample,
            "inference_logical_lookup_total": int(n_test * lookups_per_sample),
            "inference_mode": "exact packed-uint64 codeword decode + precomputed holographic score lookup + 12-way WTA + hard +/-8 spike logits",
            "exact_decode_assumption": "PREC-1 events are exact 4-of-64 codewords; non-codebook events raise ValueError",
        },
    }
