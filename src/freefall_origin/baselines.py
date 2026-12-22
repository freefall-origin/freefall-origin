"""Dense backpropagation-trained baselines for the PG-PAN experiments."""
from __future__ import annotations

import time
import numpy as np


def train_torch_model(
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    hidden: int | None = 64,
    epochs: int = 20,
    lr: float = 2e-3,
    batch_size: int = 256,
    seed: int = 0,
    threads: int = 2,
    metric: str = "topk",
) -> dict:
    """Train a dense linear or one-hidden-layer ReLU MLP with Adam + BCE.

    Both models have approximately the same parameter count as the PG-PAN
    matrix when D=128 and hidden=64. `metric="bits"` reports per-bit threshold
    metrics instead of top-k sparse-pattern metrics.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    D = Xtr.shape[1]
    if hidden is None:
        model: nn.Module = nn.Linear(D, D)
        name = "dense_linear_adam"
    else:
        model = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, D))
        name = f"dense_mlp{hidden}_adam"
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    ytr = torch.from_numpy(np.ascontiguousarray(Ytr, dtype=np.float32))
    xte = torch.from_numpy(np.ascontiguousarray(Xte, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    n = len(xtr)
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, ytr[idx])
            loss.backward()
            opt.step()
    wall = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        z = model(xte).numpy()
    from .metrics import binary_metrics, bce_from_logits, evaluate_binary_bits
    if metric == "bits":
        out = evaluate_binary_bits(z, Yte)
    else:
        out = binary_metrics(z, Yte)
        out["bce"] = bce_from_logits(z, Yte)
    out["wall_seconds"] = float(wall)
    out["epochs"] = int(epochs)
    out["params"] = int(sum(p.numel() for p in model.parameters()))
    out["name"] = name
    out["samples_seen"] = int(n * epochs)
    out["wall_seconds_including_eval"] = float(time.perf_counter() - t0)
    return out


def train_torch_model_curves(
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    Xte: np.ndarray,
    Yte: np.ndarray,
    hidden: int | None = 64,
    epochs: int = 20,
    lr: float = 2e-3,
    batch_size: int = 256,
    seed: int = 0,
    threads: int = 2,
) -> dict:
    """Train a dense baseline and record a test-metric checkpoint after each epoch.

    Training time is measured around optimizer steps only; checkpoint evaluation
    is outside the timing window. Dense training MACs are estimated analytically:
    forward plus backward (about 2x forward) for each example.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    D = Xtr.shape[1]
    if hidden is None:
        model: nn.Module = nn.Linear(D, D)
        name = "dense_linear_adam"
        per_sample_train_macs = 3 * D * D
    else:
        model = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, D))
        name = f"dense_mlp{hidden}_adam"
        per_sample_train_macs = 6 * D * hidden
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    ytr = torch.from_numpy(np.ascontiguousarray(Ytr, dtype=np.float32))
    xte = torch.from_numpy(np.ascontiguousarray(Xte, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    n = len(xtr)
    from .metrics import binary_metrics, bce_from_logits

    cumulative_train_seconds = 0.0
    total_start = time.perf_counter()
    curve: list[dict] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, ytr[idx])
            loss.backward()
            opt.step()
        cumulative_train_seconds += time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            z = model(xte).numpy()
        metrics = binary_metrics(z, Yte)
        metrics["bce"] = bce_from_logits(z, Yte)
        metrics["epoch"] = int(epoch)
        metrics["cumulative_train_seconds"] = float(cumulative_train_seconds)
        metrics["samples_seen"] = int(n * epoch)
        curve.append(metrics)

    out = dict(curve[-1])
    out.update({
        "name": name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "epochs": int(epochs),
        "lr": float(lr),
        "per_sample_train_macs": int(per_sample_train_macs),
        "total_train_macs": int(n * epochs * per_sample_train_macs),
        "wall_seconds": float(cumulative_train_seconds),
        "wall_seconds_including_eval": float(time.perf_counter() - total_start),
        "curve": curve,
    })
    return out
