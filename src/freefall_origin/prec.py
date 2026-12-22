"""H07 PREC Stage 1 prototype: fixed sparse reservoir + gated local readout.

A fixed sparse recurrent reservoir processes sparse event steps and a blank
delay; features at the end of the delay are concatenated with a query one-hot.
Only the linear readout adapts, using the local residual-gated delta rule
with threshold theta. No backpropagation through time is used.

Stage 1 screening prototype (docs/STAGE1_PROTOCOL.md), not a validated
general temporal architecture.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

D = 64
S = 4
C = 12
L = 4
DELAY = 8
N = 128
RHO = 0.9
SPARSITY = 0.10


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def make_prec_task(seed: int, *, n_train: int = 2000, n_test: int = 400) -> dict:
    """Create a fixed delayed sparse event recall task.

    Seed formulas fixed by protocol:
      codebook: 9_070_000 + seed
      train trials: 9_072_000 + seed
      test trials: 9_073_000 + seed
    """
    rng = np.random.default_rng(9_070_000 + int(seed))
    codewords = np.zeros((C, D), dtype=np.float32)
    for c in range(C):
        idx = rng.choice(D, size=S, replace=False)
        codewords[c, idx] = 1.0

    def trials(n: int, s: int):
        r = np.random.default_rng(s)
        symbols = r.integers(0, C, size=(n, L))
        qpos = np.tile(np.arange(L), (n + L - 1) // L)[:n].copy()
        r.shuffle(qpos)
        rows = np.arange(n)
        events = codewords[symbols].astype(np.float32)  # (n, L, D)
        targets = events[rows, qpos].astype(np.float32)  # (n, D)
        query = np.eye(L, dtype=np.float32)[qpos]
        Xflat = np.concatenate([events.reshape(n, L * D), query], axis=1).astype(np.float32)
        seq = np.zeros((n, L + DELAY, D), dtype=np.float32)
        seq[:, :L, :] = events
        return {
            "events": events, "query": query, "Y": targets,
            "Xflat": Xflat, "seq": seq, "symbols": symbols, "qpos": qpos,
        }

    train = trials(n_train, 9_072_000 + int(seed))
    test = trials(n_test, 9_073_000 + int(seed))
    return {"seed": int(seed), "codewords": codewords, "train": train, "test": test,
            "D": D, "S": S, "C": C, "L": L, "DELAY": DELAY}


def make_reservoir(seed: int, *, d_in: int = D, n: int = N,
                   sparsity: float = SPARSITY, rho: float = RHO):
    """Fixed sparse W_in (d_in x n) and recurrent U (n x n), CSR float32."""
    rng = np.random.default_rng(9_070_500 + int(seed))
    mask_in = rng.random((d_in, n)) < sparsity
    vals_in = (rng.uniform(-1.0, 1.0, size=(d_in, n)) * mask_in).astype(np.float32)
    mask_u = rng.random((n, n)) < sparsity
    np.fill_diagonal(mask_u, False)
    vals_u = (rng.uniform(-1.0, 1.0, size=(n, n)) * mask_u).astype(np.float32)
    # Power iteration for spectral radius of dense U0, then scale.
    v = rng.normal(size=n).astype(np.float64)
    v /= np.linalg.norm(v) + 1e-12
    for _ in range(40):
        w = v @ vals_u.astype(np.float64)
        nrm = np.linalg.norm(w)
        if nrm < 1e-12:
            break
        v = w / nrm
    radius = float(np.linalg.norm(v @ vals_u.astype(np.float64)))
    if radius > 1e-12:
        vals_u = (vals_u * (rho / radius)).astype(np.float32)
    W_in = sparse.csr_matrix(vals_in)
    U = sparse.csr_matrix(vals_u)
    return W_in, U


def reservoir_features(events: np.ndarray, query: np.ndarray, W_in, U, alpha: float,
                       *, delay: int = DELAY) -> np.ndarray:
    """Run the fixed leaky tanh reservoir over L event + delay blank steps.

    Returns features [r_final, query, 1] of shape (n, N + L + 1).
    """
    n, steps, _ = events.shape
    n_res = U.shape[0]
    r = np.zeros((n, n_res), dtype=np.float32)
    for t in range(steps):
        drive = np.asarray(events[:, t, :] @ W_in, dtype=np.float32)
        rec = np.asarray(r @ U, dtype=np.float32)
        r = (1.0 - alpha) * r + alpha * np.tanh(drive + rec)
    for _ in range(delay):
        rec = np.asarray(r @ U, dtype=np.float32)
        r = (1.0 - alpha) * r + alpha * np.tanh(rec)
    ones = np.ones((n, 1), dtype=np.float32)
    return np.concatenate([r.astype(np.float32), query.astype(np.float32), ones], axis=1)


def fit_readout(features: np.ndarray, Y: np.ndarray, eta: float, theta: float,
                seed: int) -> tuple[np.ndarray, dict]:
    """One shuffled online pass of error-gated local delta learning."""
    n, fdim = features.shape
    n_out = Y.shape[1]
    W = np.zeros((n_out, fdim), dtype=np.float32)
    rng = np.random.default_rng(9_071_000 + int(seed))
    perm = rng.permutation(n)
    forward_macs = 0
    gated_rows = 0
    update_writes = 0
    for idx in perm:
        phi = features[idx]
        z = W @ phi
        p = sigmoid(z)
        e = Y[idx] - p
        er = np.flatnonzero(np.abs(e) > theta) if theta > 0.0 else np.arange(n_out)
        forward_macs += n_out * fdim
        if len(er):
            W[er] += eta * (e[er, None] * phi[None, :])
            gated_rows += len(er)
            update_writes += len(er) * fdim
    counts = {
        "readout_forward_macs": int(forward_macs),
        "readout_gated_rows": int(gated_rows),
        "readout_update_writes": int(update_writes),
        "readout_forward_macs_per_sample": int(n_out * fdim),
    }
    return W, counts


def fit_prec(task: dict, cfg: dict, seed: int) -> tuple[dict, dict]:
    """Build fixed reservoir, compute train features, run local readout pass."""
    alpha = float(cfg["alpha"])
    W_in, U = make_reservoir(seed)
    tr = task["train"]
    Phi = reservoir_features(tr["events"], tr["query"], W_in, U, alpha)
    W_out, counts = fit_readout(Phi, tr["Y"], cfg["eta"], cfg["theta"], seed)
    model = {"W_in": W_in, "U": U, "alpha": alpha, "W_out": W_out}
    return model, counts


def predict_prec(model: dict, events: np.ndarray, query: np.ndarray) -> np.ndarray:
    Phi = reservoir_features(events, query, model["W_in"], model["U"], model["alpha"])
    return Phi @ model["W_out"].T


def _csr_bytes(m) -> int:
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


def prec_resource_counts(model: dict, task: dict, counts: dict) -> dict:
    """Logical counters and actual stored bytes for the PREC prototype."""
    W_in, U, W_out = model["W_in"], model["U"], model["W_out"]
    n_train = len(task["train"]["events"])
    n_test = len(task["test"]["events"])
    nnz_in = int(W_in.nnz)
    nnz_u = int(U.nnz)
    feature_dim = int(W_out.shape[1])
    n_out = int(W_out.shape[0])
    reservoir_train_macs = n_train * (L * nnz_in + (L + DELAY) * nnz_u)
    readout_train_macs = int(counts["readout_forward_macs"])
    inference_macs = n_test * ((L * 4 * N) + (L + DELAY) * nnz_u + n_out * feature_dim)
    params = int(nnz_in + nnz_u + W_out.size)
    model_bytes = int(_csr_bytes(W_in) + _csr_bytes(U) + W_out.nbytes)
    return {
        "logical_forward_macs": int(reservoir_train_macs + readout_train_macs),
        "logical_update_writes": int(counts["readout_update_writes"]),
        "parameters": params,
        "model_bytes": model_bytes,
        "training_examples": int(n_train),
        "training_data_bytes": int(
            task["train"]["events"].nbytes + task["train"]["query"].nbytes + task["train"]["Y"].nbytes
        ),
        "notes": {
            "reservoir_sparse_nnz_W_in": nnz_in,
            "reservoir_sparse_nnz_U": nnz_u,
            "reservoir_train_macs": int(reservoir_train_macs),
            "readout_train_forward_macs": readout_train_macs,
            "readout_gated_rows": int(counts["readout_gated_rows"]),
            "readout_update_writes": int(counts["readout_update_writes"]),
            "inference_estimated_macs": int(inference_macs),
            "model_bytes_storage": "CSR data+indices+indptr for fixed W_in/U plus dense float32 readout W_out; logical counters are software counts, not physical equivalence.",
        },
    }
