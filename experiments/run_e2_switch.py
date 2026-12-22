"""E2: Nonstationary rule-switch experiment for the surprise gate.

The latent transition cycle is replaced by a new random cycle after 15,000 steps.
The learner is not told about the switch. We measure steady-state accuracy,
synaptic-write counts, transient write-rate opening, and recovery time.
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
    generate_stream,
    make_patterns,
    random_cycle_mapping,
)
from freefall_origin.pgpan import run_local_delta

SEEDS = [201, 202, 203, 204, 205]
K, D, S_ACTIVE = 24, 128, 8
P_DROP, P_ADD, P_JUMP = 0.16, 0.024, 0.15
PRE_STEPS, POST_STEPS = 15_000, 15_000
BLOCK = 500
ETA = 0.05
THETAS = [0.0, 0.05, 0.10]


def summarize(blocks: list[dict], theta: float) -> dict:
    starts = np.array([b["start"] for b in blocks])
    pre = [b for b in blocks if b["end"] <= PRE_STEPS]
    post_all = [b for b in blocks if b["start"] >= PRE_STEPS]
    post_late = [b for b in post_all if b["start"] >= PRE_STEPS + 3000]
    pre_f1 = float(np.mean([b["f1"] for b in pre]))
    pre_edges = float(np.mean([b["edge_updates"] for b in pre]))
    post_f1 = float(np.mean([b["f1"] for b in post_late]))
    post_edges = float(np.mean([b["edge_updates"] for b in post_late]))
    post_rows = float(np.mean([b["error_rows"] for b in post_late]))
    first = post_all[0]
    transient = post_all[:4]  # first 2,000 steps after switch
    peak_edges = float(max(b["edge_updates"] for b in transient))
    peak_abs_err = float(max(b["mean_abs_error"] for b in transient))
    pre_abs_err = float(np.mean([b["mean_abs_error"] for b in pre]))
    # first block >= 90% of the pre-switch steady-state F1
    threshold = 0.9 * pre_f1
    recovery_step = None
    for b in post_all:
        if b["f1"] >= threshold:
            recovery_step = b["end"] - PRE_STEPS
            break
    return {
        "theta": theta,
        "pre_f1_mean": pre_f1,
        "post_late_f1_mean": post_f1,
        "pre_edge_updates_per_block": pre_edges,
        "post_late_edge_updates_per_block": post_edges,
        "post_late_error_rows_per_block": post_rows,
        "first_post_block": first,
        "transient_peak_edge_updates_per_block": peak_edges,
        "transient_peak_over_pre_edges": peak_edges / pre_edges,
        "pre_mean_abs_error": pre_abs_err,
        "transient_peak_mean_abs_error": peak_abs_err,
        "transient_peak_abs_error_over_pre": peak_abs_err / pre_abs_err,
        "recovery_step_90pct_pre_f1": recovery_step,
    }


def main() -> None:
    records = []
    for seed in SEEDS:
        patterns = make_patterns(K=K, D=D, s=S_ACTIVE, seed=seed * 10 + 1)
        nxt_a = random_cycle_mapping(K=K, seed=seed * 10 + 2)
        nxt_b = random_cycle_mapping(K=K, seed=seed * 10 + 12)
        pre = generate_stream(patterns, nxt_a, StreamConfig(
            n_steps=PRE_STEPS, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 3))
        post = generate_stream(patterns, nxt_b, StreamConfig(
            n_steps=POST_STEPS, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 4))
        X = np.vstack([pre["X"], post["X"]])
        Y = np.vstack([pre["Y"], post["Y"]])
        rec = {"seed": seed, "theta": {}}
        for theta in THETAS:
            res = run_local_delta(X, Y, D=D, eta=ETA, theta=theta, block_size=BLOCK)
            # run_local_delta copies params and returns blocks
            summ = summarize(res["blocks"], theta)
            rec["theta"][str(theta)] = {
                "summary": summ,
                "blocks": res["blocks"],
                "total_wall_seconds": res["totals"]["wall_seconds"],
                "total_edge_updates": res["totals"]["edge_updates"],
            }
        records.append(rec)
        s0 = rec["theta"]["0.0"]["summary"]
        s5 = rec["theta"]["0.05"]["summary"]
        print(
            f"seed {seed}: th0 pre/post F1={s0['pre_f1_mean']:.3f}/{s0['post_late_f1_mean']:.3f} "
            f"recovery={s0['recovery_step_90pct_pre_f1']} | th.05 pre/post={s5['pre_f1_mean']:.3f}/{s5['post_late_f1_mean']:.3f} "
            f"recovery={s5['recovery_step_90pct_pre_f1']} edges/blk={s5['post_late_edge_updates_per_block']:.0f} "
            f"peak={s5['transient_peak_over_pre_edges']:.2f}x",
            flush=True,
        )
    payload = {
        "experiment": "E2_rule_switch_adaptation",
        "config": {
            "seeds": SEEDS, "K": K, "D": D, "active_bits": S_ACTIVE,
            "p_drop": P_DROP, "p_add": P_ADD, "p_jump": P_JUMP,
            "pre_steps": PRE_STEPS, "post_steps": POST_STEPS, "block": BLOCK,
            "eta": ETA, "thetas": THETAS,
        },
        "records": records,
    }
    out = ROOT / "results" / "e2_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
