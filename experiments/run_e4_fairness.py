"""E4: Fairness, sample-matching, learning curves, and wall-time matching.

Questions fixed before held-out runs:
  A. Does PG-PAN remain more sample-efficient than a one-pass dense backprop
     baseline when the dense baseline's learning rate is tuned on dev seeds?
  B. What does the gate actually buy at the same learning rate: accuracy or writes?
  C. How do dense baselines compare under (i) matched training MAC budget and
     (ii) matched CPU wall-clock training time?
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freefall_origin.baselines import train_torch_model, train_torch_model_curves
from freefall_origin.generator import (
    StreamConfig,
    generate_stream,
    make_patterns,
    random_cycle_mapping,
)
from freefall_origin.pgpan import evaluate_params, run_local_delta

DEV_SEEDS = [0, 1, 2]
HELDOUT_SEEDS = [101, 102, 103, 104, 105]
K, D, S_ACTIVE = 24, 128, 8
P_DROP, P_ADD, P_JUMP = 0.16, 0.024, 0.15
N_TRAIN, N_TEST = 25_000, 5_000
LOCAL_ETA_GRID = [0.01, 0.02, 0.05, 0.1]
LOCAL_THETAS = [0.0, 0.05]
DENSE_LR_GRID = [0.002, 0.01, 0.035, 0.1]
ONE_PASS_EPOCHS = 1
CURVE_EPOCHS = 20
CURVE_LR = 0.002
DENSE_MACS_PER_SAMPLE = {
    "linear_adam": 3 * D * D,       # forward + backward (2x forward)
    "mlp64_adam": 6 * D * 64,       # 2 layers; forward + backward (2x forward)
}


def make_data(seed: int, n_train: int = N_TRAIN, n_test: int = N_TEST):
    patterns = make_patterns(K=K, D=D, s=S_ACTIVE, seed=seed * 10 + 1)
    nxt = random_cycle_mapping(K=K, seed=seed * 10 + 2)
    train = generate_stream(patterns, nxt, StreamConfig(
        n_steps=n_train, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 3))
    test = generate_stream(patterns, nxt, StreamConfig(
        n_steps=n_test, p_drop=P_DROP, p_add=P_ADD, p_jump=P_JUMP, seed=seed * 10 + 4))
    return train, test


def aggregate(records: list[dict]) -> dict:
    keys = ["f1", "pattern_acc", "bce"]
    out = {}
    for k in keys:
        vals = [r[k] for r in records]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def run_dev_selection() -> tuple[dict, dict]:
    """Tune one-pass local eta and dense Adam lr on development seeds only."""
    local_acc = {f"{eta}|{theta}": [] for eta in LOCAL_ETA_GRID for theta in LOCAL_THETAS}
    dense_acc = {f"{model}|{lr}": [] for model in ["linear_adam", "mlp64_adam"] for lr in DENSE_LR_GRID}
    for seed in DEV_SEEDS:
        train, test = make_data(seed)
        Xtr, Ytr, Xte, Yte = train["X"], train["Y"], test["X"], test["Y"]
        for eta in LOCAL_ETA_GRID:
            for theta in LOCAL_THETAS:
                res = run_local_delta(Xtr, Ytr, D=D, eta=eta, theta=theta)
                m = evaluate_params(Xte, Yte, res["W"], res["b"])
                m["eta"] = eta
                m["theta"] = theta
                local_acc[f"{eta}|{theta}"].append(m)
        for lr in DENSE_LR_GRID:
            for model, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
                m = train_torch_model(Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=ONE_PASS_EPOCHS,
                                      lr=lr, seed=seed)
                m["lr"] = lr
                dense_acc[f"{model}|{lr}"].append(m)
        print(f"dev seed {seed} done", flush=True)

    dev_summary = {"local": {}, "dense_one_pass": {}}
    for key, recs in local_acc.items():
        eta, theta = key.split("|")
        d = aggregate(recs)
        d["eta"] = float(eta)
        d["theta"] = float(theta)
        dev_summary["local"][key] = d
    for key, recs in dense_acc.items():
        model, lr = key.split("|")
        d = aggregate(recs)
        d["lr"] = float(lr)
        dev_summary["dense_one_pass"][key] = d

    selected_local = {}
    for theta in LOCAL_THETAS:
        candidates = [(k, v) for k, v in dev_summary["local"].items() if abs(v["theta"] - theta) < 1e-12]
        # primary criterion: dev F1; tie-break: lower dev BCE
        best_key, best = max(candidates, key=lambda kv: (kv[1]["f1"]["mean"], -kv[1]["bce"]["mean"]))
        selected_local[str(theta)] = {"eta": best["eta"], "dev_f1_mean": best["f1"]["mean"],
                                      "dev_bce_mean": best["bce"]["mean"]}
    selected_dense = {}
    for model in ["linear_adam", "mlp64_adam"]:
        candidates = [(k, v) for k, v in dev_summary["dense_one_pass"].items() if k.startswith(model + "|")]
        best_key, best = max(candidates, key=lambda kv: (kv[1]["f1"]["mean"], -kv[1]["bce"]["mean"]))
        selected_dense[model] = {"lr": best["lr"], "dev_f1_mean": best["f1"]["mean"],
                                 "dev_bce_mean": best["bce"]["mean"]}
    selection = {"local": selected_local, "dense_one_pass": selected_dense}
    return dev_summary, selection


def last_epoch_within_wall(curve: list[dict], wall_budget: float) -> dict | None:
    eligible = [c for c in curve if c["cumulative_train_seconds"] <= wall_budget]
    return eligible[-1] if eligible else None


def main() -> None:
    dev_summary, selection = run_dev_selection()
    print("selection:", json.dumps(selection, indent=2), flush=True)

    records = []
    for seed in HELDOUT_SEEDS:
        train, test = make_data(seed)
        Xtr, Ytr, Xte, Yte = train["X"], train["Y"], test["X"], test["Y"]
        rec: dict = {"seed": seed}

        # Local learner: selected eta per theta, plus the original primary eta=0.05.
        local: dict = {}
        cache: dict[tuple[float, float], dict] = {}
        for label, theta in [("selected_theta_0.0", 0.0), ("selected_theta_0.05", 0.05)]:
            eta = float(selection["local"][str(theta)]["eta"])
            if (eta, theta) not in cache:
                res = run_local_delta(Xtr, Ytr, D=D, eta=eta, theta=theta)
                cache[(eta, theta)] = {
                    "eta": eta, "theta": theta,
                    "train": res["totals"],
                    "test": evaluate_params(Xte, Yte, res["W"], res["b"]),
                }
            local[label] = cache[(eta, theta)]
        for label, theta in [("primary_theta_0.0", 0.0), ("primary_theta_0.05", 0.05)]:
            eta = 0.05
            if (eta, theta) not in cache:
                res = run_local_delta(Xtr, Ytr, D=D, eta=eta, theta=theta)
                cache[(eta, theta)] = {
                    "eta": eta, "theta": theta,
                    "train": res["totals"],
                    "test": evaluate_params(Xte, Yte, res["W"], res["b"]),
                }
            local[label] = cache[(eta, theta)]
        rec["local"] = local

        # Tuned one-pass dense baselines (same number of examples as PG-PAN: 25,000).
        one_pass = {}
        for model, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
            lr = float(selection["dense_one_pass"][model]["lr"])
            m = train_torch_model(Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=ONE_PASS_EPOCHS,
                                  lr=lr, seed=seed)
            m["lr"] = lr
            one_pass[model] = m
        rec["dense_one_pass"] = one_pass

        # Standard 20-epoch learning curves at the original baseline lr.
        curves = {}
        for model, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
            curves[model] = train_torch_model_curves(
                Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=CURVE_EPOCHS,
                lr=CURVE_LR, seed=seed)
        rec["dense_curves"] = curves

        # Compute-matched dense baselines: total training MACs <= PG-PAN forward MACs.
        local_forward_macs = int(local["primary_theta_0.05"]["train"]["forward_macs"])
        compute_matched = {"local_forward_macs": local_forward_macs}
        for model, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
            per_sample = DENSE_MACS_PER_SAMPLE[model]
            n_budget = int(local_forward_macs // per_sample)
            lr = float(selection["dense_one_pass"][model]["lr"])
            t0 = time.perf_counter()
            m = train_torch_model(Xtr[:n_budget], Ytr[:n_budget], Xte, Yte, hidden=hidden,
                                  epochs=1, lr=lr, seed=seed)
            m["lr"] = lr
            m["n_train_used"] = int(n_budget)
            m["estimated_train_macs"] = int(n_budget * per_sample)
            m["per_sample_train_macs"] = int(per_sample)
            m["wall_seconds_total"] = float(time.perf_counter() - t0)
            compute_matched[model] = m
        rec["compute_matched"] = compute_matched

        # Wall-time-matched dense baselines: first/last epoch checkpoint fitting in
        # the same training wall time as the primary gated local learner.
        local_target = float(local["primary_theta_0.05"]["train"]["wall_seconds"])
        wall_matched = {"local_wall_seconds": local_target}
        for model in ["linear_adam", "mlp64_adam"]:
            chk = last_epoch_within_wall(curves[model]["curve"], local_target)
            wall_matched[model] = {
                "matched_epoch": None if chk is None else int(chk["epoch"]),
                "matched_wall_seconds": None if chk is None else float(chk["cumulative_train_seconds"]),
                "f1": None if chk is None else float(chk["f1"]),
                "pattern_acc": None if chk is None else float(chk["pattern_acc"]),
                "bce": None if chk is None else float(chk["bce"]),
                "full_curve_final_f1": float(curves[model]["f1"]),
                "full_curve_total_wall_seconds": float(curves[model]["wall_seconds"]),
            }
        rec["wall_matched"] = wall_matched

        records.append(rec)
        l0 = local["selected_theta_0.0"]["test"]
        l5 = local["selected_theta_0.05"]["test"]
        lp5 = local["primary_theta_0.05"]["test"]
        print(
            f"seed {seed}: local(sel) F1={l0['f1']:.4f}/{l5['f1']:.4f} | "
            f"local(primary) F1={lp5['f1']:.4f} | one-pass lin/mlp F1="
            f"{one_pass['linear_adam']['f1']:.4f}/{one_pass['mlp64_adam']['f1']:.4f} | "
            f"wall-matched eps lin/mlp={wall_matched['linear_adam']['matched_epoch']}/"
            f"{wall_matched['mlp64_adam']['matched_epoch']} | "
            f"compute-matched F1={compute_matched['linear_adam']['f1']:.3f}/"
            f"{compute_matched['mlp64_adam']['f1']:.3f}",
            flush=True,
        )

    payload = {
        "experiment": "E4_fairness_compute_walltime_matching",
        "config": {
            "dev_seeds": DEV_SEEDS, "heldout_seeds": HELDOUT_SEEDS,
            "K": K, "D": D, "active_bits": S_ACTIVE,
            "p_drop": P_DROP, "p_add": P_ADD, "p_jump": P_JUMP,
            "n_train": N_TRAIN, "n_test": N_TEST,
            "local_eta_grid": LOCAL_ETA_GRID, "local_thetas": LOCAL_THETAS,
            "dense_lr_grid": DENSE_LR_GRID, "one_pass_epochs": ONE_PASS_EPOCHS,
            "curve_epochs": CURVE_EPOCHS, "curve_lr": CURVE_LR,
            "dense_macs_per_sample": DENSE_MACS_PER_SAMPLE,
            "selection_note": "Local eta and dense Adam lr selected on dev seeds 0-2 only; held-out seeds 101-105 were not used for selection. Compute-matched dense budget uses PG-PAN active-input forward MACs and an analytic dense forward+backward estimate.",
        },
        "dev_selection_summary": dev_summary,
        "selection": selection,
        "records": records,
    }
    out = ROOT / "results" / "e4_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
