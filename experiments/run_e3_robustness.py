"""E3: Generalization across cue-corruption levels not used in training.

Models are trained once at base noise (p_drop=0.16, p_add=0.024) on the E1
training stream and evaluated on fresh test streams whose corruption probabilities
are scaled by a multiplier in {0, 0.5, 1, 1.5, 2, 2.5}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
N_TRAIN, N_TEST = 25_000, 3_000
ETA = 0.05
MULTIPLIERS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
THETAS = [0.0, 0.05, 0.1]


def main() -> None:
    records = []
    for seed in SEEDS:
        patterns = make_patterns(K=K, D=D, s=S_ACTIVE, seed=seed * 10 + 1)
        nxt = random_cycle_mapping(K=K, seed=seed * 10 + 2)
        train = generate_stream(patterns, nxt, StreamConfig(
            n_steps=N_TRAIN, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 3))
        models = {}
        for theta in THETAS:
            res = run_local_delta(train["X"], train["Y"], D=D, eta=ETA, theta=theta)
            models[theta] = (res["W"], res["b"])
        rec = {"seed": seed, "conditions": {}}
        for m in MULTIPLIERS:
            test = generate_stream(patterns, nxt, StreamConfig(
                n_steps=N_TEST, p_drop=min(P_DROP * m, 0.49), p_add=min(P_ADD * m, 0.45),
                p_jump=P_JUMP, seed=seed * 10 + 100 + int(m * 10)))
            cond = {"p_drop": min(P_DROP * m, 0.49), "p_add": min(P_ADD * m, 0.45), "models": {}}
            for theta in THETAS:
                W, b = models[theta]
                cond["models"][str(theta)] = evaluate_params(test["X"], test["Y"], W, b)
            pred_next = bayes_next_state_predictor(
                patterns, nxt, test["X"], cond["p_drop"], cond["p_add"], P_JUMP)
            cond["bayes"] = evaluate_codeword_predictions(pred_next, patterns, test["Y"])
            cond["bayes"]["next_state_accuracy"] = float((pred_next == test["next_state"]).mean())
            rec["conditions"][str(m)] = cond
        records.append(rec)
        print(f"seed {seed} done", flush=True)
    out = ROOT / "results" / "e3_results.json"
    out.write_text(json.dumps({
        "experiment": "E3_noise_generalization",
        "config": {"seeds": SEEDS, "K": K, "D": D, "active_bits": S_ACTIVE,
                   "base_p_drop": P_DROP, "base_p_add": P_ADD, "p_jump": P_JUMP,
                   "n_train": N_TRAIN, "n_test": N_TEST, "eta": ETA,
                   "multipliers": MULTIPLIERS, "thetas": THETAS},
        "records": records,
    }, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
