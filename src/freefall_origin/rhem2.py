"""H08 Stage 2 — RHEM field-readout prototype (RHEM-F) and scalable task maker.

See docs/STAGE2_PROTOCOL_H08.md (pre-registered before held-out runs).

RHEM-F keeps the Stage 1 physics/math mechanism (B phase banks, averaged phase
correlation W[t,q,j], fixed codebook C, no backprop, no training scenes, zero
fitted weights) but replaces the exact packed-uint64 key lookup with the
equivalent field readout:

    field_j(q) = sum_t W[t, q, j] * x_t[j]
    score[c]   = sum_j field_j(q) * C[c, j]
    pred       = argmax_c score[c]

On exact codewords x_t = C[s_t] this equals sum_t K[t,q,s_t,c] from Stage 1
(K[t,q,s,c] = sum_j W[t,q,j] C[s,j] C[c,j]); it also accepts noisy/partial
binary events and irregular-timing inputs. Stored model: C (C x D) + W
(T x T x D) float32. W is synthesized from theta ~ Uniform(0, 2*pi).
"""
from __future__ import annotations

import numpy as np

B = 4
PHASE_SEED_BASE_2 = 9_180_000
CODEBOOK_SEED_BASE_2 = 9_170_000
TRAIN_SEED_BASE_2 = 9_172_000
TEST_SEED_BASE_2 = 9_173_000
NOISE_TRAIN_SEED_BASE_2 = 9_174_000
NOISE_TEST_SEED_BASE_2 = 9_175_000
SPIKE_GAIN = 16.0
SPIKE_OFFSET = 8.0


def _corrupt_events(events: np.ndarray, noise: dict, rng: np.random.Generator) -> np.ndarray:
    mode = str(noise.get("mode", "none"))
    p = float(noise.get("p", 0.0))
    if mode == "none" or p <= 0.0:
        return events
    if mode == "flip":
        mask = rng.random(events.shape) < p
        return np.logical_xor(events > 0.5, mask).astype(np.float32)
    if mode == "erase":
        keep = rng.random(events.shape) >= p
        return (events * keep).astype(np.float32)
    raise ValueError(f"unknown noise mode: {mode!r}")


def make_prec2_task(
    seed: int,
    *,
    C: int = 12,
    D: int = 64,
    S: int = 4,
    T: int = 4,
    n_events: int | None = None,
    noise: dict | None = None,
    n_train: int = 2000,
    n_test: int = 400,
) -> dict:
    """Create a parameterized sparse-event positional recall task (PREC-2).

    T total slots; n_events occupied by distinct-slot sparse codewords (defaults
    to T, giving the contiguous PREC-1 layout). Query is a one-hot over the T
    slots and targets the clean codeword at the queried occupied slot.

    Fixed seed formulas:
      codebook: 9_170_000 + seed
      train trials: 9_172_000 + seed
      test trials: 9_173_000 + seed
      noise train: 9_174_000 + seed ; noise test: 9_175_000 + seed
    """
    if n_events is None:
        n_events = T
    if not (1 <= n_events <= T):
        raise ValueError("need 1 <= n_events <= T")
    if not (1 <= S <= D):
        raise ValueError("need 1 <= S <= D")
    rng = np.random.default_rng(CODEBOOK_SEED_BASE_2 + int(seed))
    codewords = np.zeros((C, D), dtype=np.float32)
    for c in range(C):
        idx = rng.choice(D, size=S, replace=False)
        codewords[c, idx] = 1.0
    packed = np.packbits((codewords > 0.5).astype(np.uint8), axis=1)
    if len({row.tobytes() for row in packed}) != C:
        raise ValueError("duplicate codewords generated; choose another config/seed")
    noise_spec = {"mode": "none", "p": 0.0} if noise is None else dict(noise)

    def trials(n: int, trial_seed_base: int, noise_rng: np.random.Generator) -> dict:
        r = np.random.default_rng(trial_seed_base + int(seed))
        symbols = r.integers(0, C, size=(n, n_events))
        rows = np.arange(n)
        if T == n_events:
            slots = np.tile(np.arange(T), (n + T - 1) // T)[:n].copy()
            r.shuffle(slots)
            slot_mat = slots[:, None] + np.zeros((1, n_events), dtype=np.int64)
        else:
            slot_mat = np.sort(np.argsort(r.random((n, T)), axis=1)[:, :n_events], axis=1)
        clean = np.zeros((n, T, D), dtype=np.float32)
        clean[rows[:, None], slot_mat] = codewords[symbols]
        qidx = np.tile(np.arange(n_events), (n + n_events - 1) // n_events)[:n].copy()
        r.shuffle(qidx)
        qslot = slot_mat[rows, qidx]
        query = np.eye(T, dtype=np.float32)[qslot]
        Y = clean[rows, qslot].astype(np.float32)
        events = _corrupt_events(clean, noise_spec, noise_rng)
        Xflat = np.concatenate([events.reshape(n, T * D), query], axis=1).astype(np.float32)
        return {
            "events": events, "clean_events": clean, "query": query, "Y": Y,
            "Xflat": Xflat, "symbols": symbols, "qslot": qslot,
        }

    train = trials(n_train, TRAIN_SEED_BASE_2, np.random.default_rng(NOISE_TRAIN_SEED_BASE_2 + int(seed)))
    test = trials(n_test, TEST_SEED_BASE_2, np.random.default_rng(NOISE_TEST_SEED_BASE_2 + int(seed)))
    return {
        "seed": int(seed), "codewords": codewords, "train": train, "test": test,
        "D": int(D), "S": int(S), "C": int(C), "T": int(T), "n_events": int(n_events),
        "noise": noise_spec,
    }


def fit_rhem2(task: dict, seed: int, *, b: int = B) -> dict:
    """Build fixed phase-correlation memory W and codebook C (no train split)."""
    c = np.ascontiguousarray(task["codewords"], dtype=np.float32)
    n_sym, d = c.shape
    t_slots = int(task["T"])
    rng = np.random.default_rng(PHASE_SEED_BASE_2 + int(seed))
    theta = rng.uniform(0.0, 2.0 * np.pi, size=(int(b), t_slots, d)).astype(np.float32)
    w = np.zeros((t_slots, t_slots, d), dtype=np.float32)
    for k in range(int(b)):
        diff = theta[k][:, None, :] - theta[k][None, :, :]
        w += np.cos(diff).astype(np.float32)
    w /= float(b)
    return {
        "C": c,
        "W": np.ascontiguousarray(w),
        "gain": np.float32(SPIKE_GAIN),
        "offset": np.float32(SPIKE_OFFSET),
    }


def rhem2_field_scores(model: dict, events: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Continuous field scores (n, n_sym) from raw binary events and slot query."""
    ev = np.asarray(events, dtype=np.float32)
    qu = np.asarray(query, dtype=np.float32)
    n, t_slots, d = ev.shape
    if t_slots != model["W"].shape[0]:
        raise ValueError("event slot count does not match W")
    q = qu.argmax(axis=1).astype(np.int64)
    wq = np.moveaxis(model["W"][:, q, :], 1, 0)  # (n, T_t, D)
    field = np.einsum("ntd,ntd->nd", wq, ev)
    return field @ model["C"].T


def predict_rhem2(model: dict, events: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Field readout + winner-take-all cleanup -> hard +/-8 spike logits."""
    scores = rhem2_field_scores(model, events, query)
    pred = scores.argmax(axis=1)
    return model["C"][pred] * model["gain"] - model["offset"]


def rhem2_resource_counts(model: dict, task: dict) -> dict:
    """Logical accounting and stored bytes for RHEM-F (zero fitted weights)."""
    c = model["C"]
    w = model["W"]
    n_sym, d = c.shape
    t_slots = w.shape[0]
    n_test = len(task["test"]["events"])
    params = int(c.size + w.size)
    model_bytes = int(c.nbytes + w.nbytes)
    field_macs = int(t_slots * d)
    score_macs = int(n_sym * d)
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
            "fit_synthesis_cosines": int(B * t_slots * t_slots * d),
            "stored_tables": f"C float32 ({n_sym}x{d}) + W float32 ({t_slots}x{t_slots}x{d}); theta not stored",
            "parameters": "stored float32 table values (C + W); zero fitted weights",
            "model_bytes": f"actual float32 bytes: C {c.nbytes} + W {w.nbytes} = {model_bytes}",
            "training_data_used": "none (task codebook only)",
            "inference_field_macs_per_sample": field_macs,
            "inference_score_macs_per_sample": score_macs,
            "inference_estimated_macs_per_sample": field_macs + score_macs,
            "inference_logical_estimated_total": int(n_test * (field_macs + score_macs)),
            "inference_mode": "field recall sum_t W[t,q]*x_t, codebook correlation scores, n_sym-way WTA, hard +/-8 spike logits",
            "noise_handling": "field readout accepts arbitrary binary events (partial/noisy/blank slots); no exact-key lookup",
        },
    }
