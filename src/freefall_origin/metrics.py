"""Metric helpers shared by all experiments."""
from __future__ import annotations

import numpy as np


def binary_metrics(scores: np.ndarray, Y: np.ndarray, k: int | None = None) -> dict[str, float]:
    """Top-k pattern metrics for logits/probabilities against sparse targets."""
    Yb = Y > 0.5
    if k is None:
        k = int(Yb[0].sum())
    # argpartition is O(D); top-k predictions form the emitted pattern
    top = np.argpartition(scores, -k, axis=1)[:, -k:]
    hit = np.zeros_like(Yb, dtype=bool)
    np.put_along_axis(hit, top, True, axis=1)
    tp = int((hit & Yb).sum())
    fp = int((hit & ~Yb).sum())
    fn = int((~hit & Yb).sum())
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    exact = float((hit == Yb).all(axis=1).mean())
    return {"f1": float(f1), "precision": float(prec), "recall": float(rec), "pattern_acc": exact}


def bce_from_logits(logits: np.ndarray, Y: np.ndarray) -> float:
    z = np.clip(logits, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-z))
    return float(-(Y * np.log(p + 1e-9) + (1.0 - Y) * np.log(1.0 - p + 1e-9)).mean())


def evaluate_binary_bits(logits: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Per-bit threshold metrics for targets with non-constant bit counts (e.g. XOR)."""
    Yb = Y > 0.5
    pred = logits > 0.0
    return {
        "bit_accuracy": float((pred == Yb).mean()),
        "exact_pattern": float((pred == Yb).all(axis=1).mean()),
        "bce": bce_from_logits(logits, Y),
    }


def evaluate_codeword_predictions(next_state_pred: np.ndarray, patterns: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Metrics for predictors that output a whole codeword (one next state)."""
    P = (patterns[next_state_pred] > 0.5)
    Yb = Y > 0.5
    tp = int((P & Yb).sum())
    fp = int((P & ~Yb).sum())
    fn = int((~P & Yb).sum())
    prec = tp / (tp + fp + 1e-12)
    rec = tp / (tp + fn + 1e-12)
    return {
        "f1": float(2 * prec * rec / (prec + rec + 1e-12)),
        "precision": float(prec),
        "recall": float(rec),
        "pattern_acc": float((P == Yb).all(axis=1).mean()),
    }
