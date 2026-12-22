"""E5: Stress tests for PG-PAN on synthetic sparse-event streams (negative controls included).

Pre-declared protocol (fixed before running held-out seeds 301-305):
  a) Capacity / load sweep at D=128: (K, active bits) in
     (24,8), (48,8), (96,8), (24,16), (24,32). One-pass local learner with E4-selected
     eta=0.01 and theta in {0, 0.05} vs tuned one-pass dense linear/MLP-64 (lr=0.035)
     and the exact Bayes reference.
  b) Multiple abrupt switches: 5 consecutive random-cycle mappings, 10,000 steps each
     (50,000 total), block 500; eta=0.05, theta in {0, 0.05, 0.10} (E2 operating point).
     For each switch, recovery to 90% of the last 3,000-step pre-switch F1 within
     4,000 steps; write rate and transient mean |error| before vs after.
  c) Gradual drift: linear ramp from mapping A to B over steps 5,000-25,000 of a
     30,000-step stream; same eta/thetas; pre/ramp/post F1, transient |error|, writes.
  d) XOR negative control (expected linear-model failure): D=16 uniform bits, target
     y_j = x_j XOR x_{j+1 mod 16}; local learner theta in {0, 0.05} vs 20-epoch dense
     linear and MLP-64 (lr=0.01). Per-bit accuracy, exact pattern, BCE.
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
    generate_drift_stream,
    generate_stream,
    make_patterns,
    random_cycle_mapping,
)
from freefall_origin.metrics import evaluate_binary_bits, evaluate_codeword_predictions
from freefall_origin.pgpan import evaluate_params, run_local_delta

SEEDS = [301, 302, 303, 304, 305]
D = 128
P_DROP, P_ADD, P_JUMP = 0.16, 0.024, 0.15
BLOCK = 500

CAP_CONFIGS = [("K24_s8", 24, 8), ("K48_s8", 48, 8), ("K96_s8", 96, 8),
               ("K24_s16", 24, 16), ("K24_s32", 24, 32)]
CAP_NTRAIN, CAP_NTEST = 25_000, 5_000
CAP_ETA = 0.01
CAP_THETAS = [0.0, 0.05]
CAP_DENSE_LR = 0.035

SWITCH_REGIMES = 5
SWITCH_SEG = 10_000
SWITCH_ETA = 0.05
SWITCH_THETAS = [0.0, 0.05, 0.10]
SWITCH_PRE_WINDOW = 3_000
SWITCH_POST_WINDOW = 4_000
SWITCH_RECOV_FRACTION = 0.90

DRIFT_N = 30_000
RAMP_START, RAMP_END = 5_000, 25_000
DRIFT_ETA = 0.05
DRIFT_THETAS = [0.0, 0.05, 0.10]

XOR_D = 16
XOR_NTRAIN, XOR_NTEST = 30_000, 5_000
XOR_ETA = 0.05
XOR_THETAS = [0.0, 0.05]
XOR_DENSE_LR = 0.01
XOR_DENSE_EPOCHS = 20

BLOCK_KEYS = ["start", "end", "f1", "pattern_acc", "bce", "mean_abs_error",
              "edge_updates", "error_rows", "active_bits"]


def compact_blocks(blocks: list[dict]) -> list[dict]:
    return [{k: b[k] for k in BLOCK_KEYS} for b in blocks]


def run_capacity() -> list[dict]:
    records = []
    for seed in SEEDS:
        rec: dict = {"seed": seed, "configs": {}}
        for idx, (name, Kc, Sc) in enumerate(CAP_CONFIGS):
            base = seed * 10_000 + idx * 100
            patterns = make_patterns(K=Kc, D=D, s=Sc, seed=base + 1)
            nxt = random_cycle_mapping(K=Kc, seed=base + 2)
            train = generate_stream(patterns, nxt, StreamConfig(
                n_steps=CAP_NTRAIN, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=base + 3))
            test = generate_stream(patterns, nxt, StreamConfig(
                n_steps=CAP_NTEST, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=base + 4))
            Xtr, Ytr, Xte, Yte = train["X"], train["Y"], test["X"], test["Y"]
            c: dict = {"K": Kc, "s": Sc, "local": {}, "dense_one_pass": {}}
            for theta in CAP_THETAS:
                res = run_local_delta(Xtr, Ytr, D=D, eta=CAP_ETA, theta=theta)
                c["local"][str(theta)] = {
                    "test": evaluate_params(Xte, Yte, res["W"], res["b"]),
                    "train": res["totals"],
                }
            for label, hidden in [("linear", None), ("mlp64", 64)]:
                m = train_torch_model(Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=1,
                                      lr=CAP_DENSE_LR, seed=seed)
                c["dense_one_pass"][label] = m
            pred = bayes_next_state_predictor(patterns, nxt, Xte, P_DROP, P_ADD, P_JUMP)
            bm = evaluate_codeword_predictions(pred, patterns, Yte)
            bm["next_state_accuracy"] = float((pred == test["next_state"]).mean())
            c["bayes"] = bm
            rec["configs"][name] = c
            l5 = c["local"]["0.05"]["test"]
            mlp = c["dense_one_pass"]["mlp64"]
            print(f"seed {seed} cap {name}: bayesPA={bm['pattern_acc']:.3f} "
                  f"local.05 F1={l5['f1']:.3f}/PA={l5['pattern_acc']:.3f}/BCE={l5['bce']:.3f} "
                  f"linearF1={c['dense_one_pass']['linear']['f1']:.3f} "
                  f"mlpF1={mlp['f1']:.3f}/PA={mlp['pattern_acc']:.3f}", flush=True)
        records.append(rec)
    return records


def summarize_switch_blocks(blocks: list[dict], segment_steps: int) -> dict:
    switches = []
    for i in range(SWITCH_REGIMES - 1):
        b = segment_steps * (i + 1)
        pre = [x for x in blocks if x["end"] <= b and x["start"] >= b - SWITCH_PRE_WINDOW]
        post = [x for x in blocks if x["start"] >= b and x["end"] <= b + SWITCH_POST_WINDOW]
        pre_f1 = float(np.mean([x["f1"] for x in pre]))
        threshold = SWITCH_RECOV_FRACTION * pre_f1
        recovery = None
        for x in post:
            if x["f1"] >= threshold:
                recovery = int(x["end"] - b)
                break
        post_last = post[-2:]
        pre_edges = float(np.mean([x["edge_updates"] for x in pre]))
        post_edges = float(np.mean([x["edge_updates"] for x in post_last]))
        pre_abs = float(np.mean([x["mean_abs_error"] for x in pre]))
        peak_abs = float(max(x["mean_abs_error"] for x in post))
        switches.append({
            "switch_step": int(b),
            "pre_f1": pre_f1,
            "threshold_90pct_pre": threshold,
            "first_post_block_f1": float(post[0]["f1"]),
            "min_post_block_f1": float(min(x["f1"] for x in post)),
            "last_post_f1": float(np.mean([x["f1"] for x in post_last])),
            "recovery_step": recovery,
            "pre_edges_per_block": pre_edges,
            "post_last_edges_per_block": post_edges,
            "write_ratio_pre_over_post": pre_edges / post_edges,
            "pre_mean_abs_error": pre_abs,
            "peak_post_mean_abs_error": peak_abs,
            "peak_abs_error_over_pre": peak_abs / pre_abs,
        })
    recovered = [s["recovery_step"] for s in switches if s["recovery_step"] is not None]
    summary = {
        "switches": switches,
        "recovered_count": len(recovered),
        "switch_count": len(switches),
        "mean_recovery_step": float(np.mean(recovered)) if recovered else None,
        "mean_pre_f1": float(np.mean([s["pre_f1"] for s in switches])),
        "mean_first_post_f1": float(np.mean([s["first_post_block_f1"] for s in switches])),
        "mean_last_post_f1": float(np.mean([s["last_post_f1"] for s in switches])),
        "mean_write_ratio_pre_over_post": float(np.mean([s["write_ratio_pre_over_post"] for s in switches])),
        "mean_peak_abs_error_over_pre": float(np.mean([s["peak_abs_error_over_pre"] for s in switches])),
    }
    return summary


def run_switches() -> list[dict]:
    records = []
    for seed in SEEDS:
        base = seed * 10_000 + 1_000
        patterns = make_patterns(K=24, D=D, s=8, seed=base + 1)
        mappings = [random_cycle_mapping(K=24, seed=base + 10 * i + 2) for i in range(SWITCH_REGIMES)]
        segs = [generate_stream(patterns, mappings[i], StreamConfig(
            n_steps=SWITCH_SEG, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP,
            seed=base + 10 * i + 3)) for i in range(SWITCH_REGIMES)]
        X = np.vstack([s["X"] for s in segs])
        Y = np.vstack([s["Y"] for s in segs])
        rec = {"seed": seed, "theta": {}}
        for theta in SWITCH_THETAS:
            res = run_local_delta(X, Y, D=D, eta=SWITCH_ETA, theta=theta, block_size=BLOCK)
            rec["theta"][str(theta)] = {
                "summary": summarize_switch_blocks(res["blocks"], SWITCH_SEG),
                "blocks": compact_blocks(res["blocks"]),
                "total_wall_seconds": res["totals"]["wall_seconds"],
                "total_edge_updates": res["totals"]["edge_updates"],
            }
        records.append(rec)
        s0 = rec["theta"]["0.0"]["summary"]
        s5 = rec["theta"]["0.05"]["summary"]
        print(f"seed {seed} switches: th0 rec={s0['mean_recovery_step']} "
              f"({s0['recovered_count']}/{s0['switch_count']}) "
              f"th.05 rec={s5['mean_recovery_step']} ({s5['recovered_count']}/{s5['switch_count']}) "
              f"write_ratio_0.05={s5['mean_write_ratio_pre_over_post']:.2f}", flush=True)
    return records


def summarize_drift_blocks(blocks: list[dict]) -> dict:
    pre = [b for b in blocks if b["end"] <= RAMP_START and b["start"] >= RAMP_START - 3_000]
    ramp = [b for b in blocks if b["start"] >= RAMP_START and b["end"] <= RAMP_END]
    post = [b for b in blocks if b["start"] >= RAMP_END + 2_000]
    pre_f1 = float(np.mean([b["f1"] for b in pre]))
    post_f1 = float(np.mean([b["f1"] for b in post]))
    ramp_f1 = float(np.mean([b["f1"] for b in ramp]))
    ramp_min_f1 = float(min(b["f1"] for b in ramp))
    pre_abs = float(np.mean([b["mean_abs_error"] for b in pre]))
    ramp_peak_abs = float(max(b["mean_abs_error"] for b in ramp))
    post_abs = float(np.mean([b["mean_abs_error"] for b in post]))
    return {
        "pre_f1": pre_f1,
        "ramp_mean_f1": ramp_f1,
        "ramp_min_f1": ramp_min_f1,
        "ramp_min_over_pre": ramp_min_f1 / pre_f1,
        "post_f1": post_f1,
        "pre_mean_abs_error": pre_abs,
        "ramp_peak_mean_abs_error": ramp_peak_abs,
        "ramp_peak_abs_error_over_pre": ramp_peak_abs / pre_abs,
        "post_mean_abs_error": post_abs,
        "pre_edges_per_block": float(np.mean([b["edge_updates"] for b in pre])),
        "ramp_edges_per_block": float(np.mean([b["edge_updates"] for b in ramp])),
        "post_edges_per_block": float(np.mean([b["edge_updates"] for b in post])),
    }


def run_drift() -> list[dict]:
    records = []
    for seed in SEEDS:
        base = seed * 10_000 + 2_000
        patterns = make_patterns(K=24, D=D, s=8, seed=base + 1)
        nxt_a = random_cycle_mapping(K=24, seed=base + 2)
        nxt_b = random_cycle_mapping(K=24, seed=base + 12)
        stream = generate_drift_stream(
            patterns, nxt_a, nxt_b, n_steps=DRIFT_N, ramp_start=RAMP_START, ramp_end=RAMP_END,
            p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=base + 3)
        X, Y = stream["X"], stream["Y"]
        rec = {"seed": seed, "theta": {}}
        for theta in DRIFT_THETAS:
            res = run_local_delta(X, Y, D=D, eta=DRIFT_ETA, theta=theta, block_size=BLOCK)
            rec["theta"][str(theta)] = {
                "summary": summarize_drift_blocks(res["blocks"]),
                "blocks": compact_blocks(res["blocks"]),
                "total_wall_seconds": res["totals"]["wall_seconds"],
                "total_edge_updates": res["totals"]["edge_updates"],
            }
        records.append(rec)
        s0 = rec["theta"]["0.0"]["summary"]
        s5 = rec["theta"]["0.05"]["summary"]
        print(f"seed {seed} drift: th0 pre/rampmin/post F1="
              f"{s0['pre_f1']:.3f}/{s0['ramp_min_f1']:.3f}/{s0['post_f1']:.3f} | "
              f"th.05={s5['pre_f1']:.3f}/{s5['ramp_min_f1']:.3f}/{s5['post_f1']:.3f} "
              f"peak_err={s5['ramp_peak_abs_error_over_pre']:.2f}x", flush=True)
    return records


def xor_data(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed * 10_000 + 3_000)
    Xtr = (rng.random((XOR_NTRAIN, XOR_D)) < 0.5).astype(np.float32)
    Ytr = np.logical_xor(Xtr > 0.5, np.roll(Xtr > 0.5, 1, axis=1)).astype(np.float32)
    Xte = (rng.random((XOR_NTEST, XOR_D)) < 0.5).astype(np.float32)
    Yte = np.logical_xor(Xte > 0.5, np.roll(Xte > 0.5, 1, axis=1)).astype(np.float32)
    return Xtr, Ytr, Xte, Yte


def run_xor() -> list[dict]:
    records = []
    for seed in SEEDS:
        Xtr, Ytr, Xte, Yte = xor_data(seed)
        rec = {"seed": seed, "local": {}, "dense": {}}
        for theta in XOR_THETAS:
            res = run_local_delta(Xtr, Ytr, D=XOR_D, eta=XOR_ETA, theta=theta)
            logits = Xte @ res["W"].T + res["b"]
            rec["local"][str(theta)] = {
                "test": evaluate_binary_bits(logits, Yte),
                "train": res["totals"],
            }
        for label, hidden in [("linear_20ep", None), ("mlp64_20ep", 64)]:
            rec["dense"][label] = train_torch_model(
                Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=XOR_DENSE_EPOCHS,
                lr=XOR_DENSE_LR, seed=seed, metric="bits")
        records.append(rec)
        l5 = rec["local"]["0.05"]["test"]
        mlp = rec["dense"]["mlp64_20ep"]
        print(f"seed {seed} xor: local.05 bitacc={l5['bit_accuracy']:.4f} "
              f"exact={l5['exact_pattern']:.4f} bce={l5['bce']:.4f} | "
              f"linear20 bitacc={rec['dense']['linear_20ep']['bit_accuracy']:.4f} | "
              f"mlp20 bitacc={mlp['bit_accuracy']:.4f} exact={mlp['exact_pattern']:.4f} "
              f"bce={mlp['bce']:.4f}", flush=True)
    return records


def main() -> None:
    payload = {
        "experiment": "E5_stress_tests",
        "config": {
            "seeds": SEEDS, "D": D, "p_drop": P_DROP, "p_add": P_ADD, "p_jump": P_JUMP,
            "block": BLOCK,
            "capacity": {"K_s": [[K, s] for _, K, s in CAP_CONFIGS], "n_train": CAP_NTRAIN,
                         "n_test": CAP_NTEST, "eta": CAP_ETA, "thetas": CAP_THETAS,
                         "dense_lr": CAP_DENSE_LR, "dense_epochs": 1},
            "switches": {"regimes": SWITCH_REGIMES, "segment_steps": SWITCH_SEG,
                         "eta": SWITCH_ETA, "thetas": SWITCH_THETAS,
                         "pre_window": SWITCH_PRE_WINDOW, "post_window": SWITCH_POST_WINDOW,
                         "recovery_fraction": SWITCH_RECOV_FRACTION},
            "drift": {"n_steps": DRIFT_N, "ramp_start": RAMP_START, "ramp_end": RAMP_END,
                      "eta": DRIFT_ETA, "thetas": DRIFT_THETAS},
            "xor": {"D": XOR_D, "n_train": XOR_NTRAIN, "n_test": XOR_NTEST, "eta": XOR_ETA,
                    "thetas": XOR_THETAS, "dense_lr": XOR_DENSE_LR,
                    "dense_epochs": XOR_DENSE_EPOCHS},
            "protocol_note": "All settings fixed before running seeds 301-305. E4-selected eta/dense lr used for capacity sweep; E2 operating eta/thetas used for switch and drift tests; XOR uses fixed lr=0.01, 20 epochs for dense 20-epoch baselines.",
        },
        "capacity": run_capacity(),
        "switches": run_switches(),
        "drift": run_drift(),
        "xor": run_xor(),
    }
    out = ROOT / "results" / "e5_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
