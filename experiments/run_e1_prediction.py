"""E1: Sparse event-transition prediction (held-out seeds).

Compares one-pass local PG-PAN at several error-gate thresholds with dense
backprop-trained linear and MLP baselines, plus an exact Bayes reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freefall_origin.baselines import train_torch_model
from freefall_origin.generator import (
    StreamConfig,
    bayes_next_state_predictor,
    generate_stream,
    make_patterns,
    random_cycle_mapping,
)
from freefall_origin.metrics import evaluate_codeword_predictions
from freefall_origin.pgpan import evaluate_params, run_local_delta

SEEDS = [101, 102, 103, 104, 105]
K, D, S_ACTIVE = 24, 128, 8
P_DROP, P_ADD, P_JUMP = 0.16, 0.024, 0.15
N_TRAIN, N_TEST = 25_000, 5_000
ETA = 0.05
THETAS = [0.0, 0.03, 0.05, 0.08, 0.10]
BASELINE_EPOCHS = 20


def run_seed(seed: int) -> dict:
    patterns = make_patterns(K=K, D=D, s=S_ACTIVE, seed=seed * 10 + 1)
    nxt = random_cycle_mapping(K=K, seed=seed * 10 + 2)
    train = generate_stream(patterns, nxt, StreamConfig(
        n_steps=N_TRAIN, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 3))
    test = generate_stream(patterns, nxt, StreamConfig(
        n_steps=N_TEST, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 4))
    Xtr, Ytr, Xte, Yte = train["X"], train["Y"], test["X"], test["Y"]

    record: dict = {"seed": seed, "local": {}, "baselines": {}, "bayes": {}}

    # Exact Bayes reference (uses the known generative model; not a learned model)
    pred_next = bayes_next_state_predictor(patterns, nxt, Xte, P_DROP, P_ADD, P_JUMP)
    record["bayes"] = evaluate_codeword_predictions(pred_next, patterns, Yte)
    true_next = test["next_state"]
    record["bayes"]["next_state_accuracy"] = float((pred_next == true_next).mean())

    for theta in THETAS:
        res = run_local_delta(Xtr, Ytr, D=D, eta=ETA, theta=theta)
        testm = evaluate_params(Xte, Yte, res["W"], res["b"])
        record["local"][str(theta)] = {
            "train": res["totals"],
            "test": testm,
        }
        del res

    for hidden, label, epochs in [(None, "linear_adam", BASELINE_EPOCHS),
                                  (64, "mlp64_adam", BASELINE_EPOCHS)]:
        record["baselines"][label] = train_torch_model(
            Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=epochs, lr=2e-3, seed=seed)

    return record


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    records = []
    for seed in SEEDS:
        rec = run_seed(seed)
        records.append(rec)
        line = f"seed {seed} done: "
        line += " ".join(f"th={t}:F1={rec['local'][str(t)]['test']['f1']:.3f}" for t in THETAS)
        line += f" | MLP F1={rec['baselines']['mlp64_adam']['f1']:.3f}"
        print(line, flush=True)
    payload = {
        "experiment": "E1_sparse_event_transition_prediction",
        "config": {
            "seeds": SEEDS, "K": K, "D": D, "active_bits": S_ACTIVE,
            "p_drop": P_DROP, "p_add": P_ADD, "p_jump": P_JUMP,
            "n_train": N_TRAIN, "n_test": N_TEST, "eta": ETA, "thetas": THETAS,
            "baseline_epochs": BASELINE_EPOCHS,
            "hyperparameter_note": "eta/theta grid selected in pilot runs on development seeds; these five seeds were not used for selection.",
        },
        "records": records,
    }
    (out_dir / "e1_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out_dir / "e1_results.json")


if __name__ == "__main__":
    main()
