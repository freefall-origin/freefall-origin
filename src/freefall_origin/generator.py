"""Synthetic sparse event streams with controlled noise and transitions.

The generator is intentionally simple and fully specified so the experiments are
reproducible. It is a test bed for mechanisms, not a model of a natural task.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StreamConfig:
    n_steps: int = 25_000
    p_drop: float = 0.16      # probability an active bit is removed from a cue
    p_add: float = 0.024      # probability an inactive bit is added to a cue
    p_jump: float = 0.15      # probability of a random state transition
    seed: int = 0
    initial_state: int | None = None


def make_patterns(K: int = 24, D: int = 128, s: int = 8, seed: int = 0) -> np.ndarray:
    """Return K distinct sparse binary codewords of dimension D with s active bits."""
    if not (0 < s < D and K > 1):
        raise ValueError("require 0 < s < D and K > 1")
    rng = np.random.default_rng(seed)
    patterns = np.zeros((K, D), dtype=np.float32)
    for k in range(K):
        patterns[k, rng.choice(D, size=s, replace=False)] = 1.0
    return patterns


def random_cycle_mapping(K: int = 24, seed: int = 0) -> np.ndarray:
    """Return a random single-cycle successor map over K states."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(K)
    nxt = np.empty(K, dtype=np.int64)
    nxt[perm] = np.roll(perm, -1)
    return nxt


def generate_stream(patterns: np.ndarray, nxt: np.ndarray, cfg: StreamConfig) -> dict[str, np.ndarray]:
    """Generate noisy cue -> clean next pattern pairs.

    At each step:
      - cue x_t is pattern[state] with active bits dropped w.p. p_drop and
        inactive bits added w.p. p_add;
      - with probability p_jump the next state is uniform over K, otherwise
        next_state = nxt[state];
      - target y_t is the clean pattern of next_state.
    """
    rng = np.random.default_rng(cfg.seed)
    K, D = patterns.shape
    x = np.empty((cfg.n_steps, D), dtype=np.float32)
    y = np.empty((cfg.n_steps, D), dtype=np.float32)
    state = np.empty(cfg.n_steps, dtype=np.int64)
    next_state = np.empty(cfg.n_steps, dtype=np.int64)
    s = int(rng.integers(K)) if cfg.initial_state is None else int(cfg.initial_state)
    for t in range(cfg.n_steps):
        cue = patterns[s].copy()
        keep = rng.random(D) > cfg.p_drop
        cue *= keep
        add = (rng.random(D) < cfg.p_add) & (patterns[s] == 0)
        cue += add
        s2 = int(rng.integers(K)) if rng.random() < cfg.p_jump else int(nxt[s])
        x[t] = cue
        y[t] = patterns[s2]
        state[t] = s
        next_state[t] = s2
        s = s2
    return {"X": x, "Y": y, "state": state, "next_state": next_state}


def generate_drift_stream(
    patterns: np.ndarray,
    nxt_a: np.ndarray,
    nxt_b: np.ndarray,
    n_steps: int,
    ramp_start: int,
    ramp_end: int,
    p_drop: float,
    p_add: float,
    p_jump: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Generate a stream whose transition map drifts linearly from A to B.

    For step t, alpha_t = clip((t - ramp_start) / (ramp_end - ramp_start), 0, 1).
    With probability alpha_t the deterministic successor comes from mapping B,
    otherwise from mapping A; with probability p_jump the next state is uniform.
    Cue corruption and targets follow the same rules as generate_stream().
    """
    if ramp_end <= ramp_start:
        raise ValueError("require ramp_end > ramp_start")
    rng = np.random.default_rng(seed)
    K, D = patterns.shape
    x = np.empty((n_steps, D), dtype=np.float32)
    y = np.empty((n_steps, D), dtype=np.float32)
    alpha = np.empty(n_steps, dtype=np.float32)
    state = np.empty(n_steps, dtype=np.int64)
    next_state = np.empty(n_steps, dtype=np.int64)
    s = int(rng.integers(K))
    for t in range(n_steps):
        cue = patterns[s].copy()
        keep = rng.random(D) > p_drop
        cue *= keep
        add = (rng.random(D) < p_add) & (patterns[s] == 0)
        cue += add
        a = float(np.clip((t - ramp_start) / (ramp_end - ramp_start), 0.0, 1.0))
        base = nxt_b[s] if rng.random() < a else nxt_a[s]
        s2 = int(rng.integers(K)) if rng.random() < p_jump else int(base)
        x[t] = cue
        y[t] = patterns[s2]
        alpha[t] = a
        state[t] = s
        next_state[t] = s2
        s = s2
    return {"X": x, "Y": y, "state": state, "next_state": next_state, "alpha": alpha}


def transition_matrix(nxt: np.ndarray, p_jump: float) -> np.ndarray:
    K = len(nxt)
    T = np.full((K, K), p_jump / K, dtype=np.float64)
    for s in range(K):
        T[s, int(nxt[s])] += 1.0 - p_jump
    return T


def bayes_next_state_predictor(
    patterns: np.ndarray,
    nxt: np.ndarray,
    X: np.ndarray,
    p_drop: float,
    p_add: float,
    p_jump: float,
) -> np.ndarray:
    """Exact posterior predictive next state under the known generative model.

    The prior over states is uniform (uniform is stationary for this transition
    matrix). Returns the most probable next state for each cue.
    """
    K, D = patterns.shape
    if p_drop == 0.0 and p_add == 0.0:
        # Noiseless cue: exact matches receive equal likelihood.
        matches = np.all((X[:, None, :] > 0.5) == (patterns[None, :, :] > 0.5), axis=2)
        loglik = np.where(matches, 0.0, -1e9)
    else:
        overlap = X.astype(np.float64) @ patterns.T.astype(np.float64)
        cue_sum = X.sum(axis=1, keepdims=True)
        s_count = patterns.sum(axis=1)[None, :]
        add_count = cue_sum - overlap
        loglik = (
            overlap * np.log(1.0 - p_drop)
            + (s_count - overlap) * np.log(p_drop)
            + add_count * np.log(p_add)
            + (D - s_count - add_count) * np.log(1.0 - p_add)
            - np.log(K)
        )
    loglik -= loglik.max(axis=1, keepdims=True)
    post = np.exp(loglik)
    post /= post.sum(axis=1, keepdims=True)
    T = transition_matrix(nxt, p_jump)
    return (post @ T).argmax(axis=1)
