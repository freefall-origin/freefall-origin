"""H05 Stage 1 screen: RVSEE role-filler retrieval vs tuned dense baselines.

Protocol: docs/STAGE1_PROTOCOL.md (pre-registered before any run).
Dev tuning on seeds 0-2; held-out report-only evaluation on seeds 701-705.
Each held-out (model, seed) runs in an isolated child with 3 timed trials.
Writes results/h05_rvsee_results.json (and dev selection inside it).
"""
from __future__ import annotations

import itertools
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from freefall_origin.resources import (
    DIAGNOSTIC_FIELDS,
    RESOURCE_AXES,
    build_resource_vector,
    environment_info,
    evaluate_resource_gate,
    measure_call,
)
from freefall_origin.rvsee import (
    DEFAULT_D,
    DEFAULT_FILLERS,
    DEFAULT_K,
    DEFAULT_ROLES,
    make_rvsee_task,
    pack_codebook,
    rvsee_model_bytes,
    rvsee_param_words,
    rvsee_predict,
)

SEEDS_DEV = [0, 1, 2]
SEEDS_HELD = [701, 702, 703, 704, 705]
DENSE_BATCH = 64
DENSE_THREADS = 2
N_TIMING_TRIALS = 3
CAPABILITY_TOL = 0.01
MARKER = "RESULT_JSON:"

DENSE_GRID = [
    {"hidden": hidden, "lr": lr, "epochs": epochs}
    for hidden in (None, 64)
    for lr in (0.003, 0.01, 0.03)
    for epochs in (8, 16)
]


def _dense_fit(Xtr, ytr, hidden, lr, epochs, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(DENSE_THREADS)
    in_dim, n_classes = Xtr.shape[1], 12
    if hidden is None:
        model = nn.Linear(in_dim, n_classes)
    else:
        model = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    ytr_t = torch.from_numpy(np.ascontiguousarray(ytr, dtype=np.int64))
    gen = torch.Generator().manual_seed(seed)
    n = len(xtr)
    steps = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start : start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr[idx])
            loss = torch.nn.functional.cross_entropy(logits, ytr_t[idx])
            loss.backward()
            opt.step()
            steps += 1
    params = int(sum(p.numel() for p in model.parameters()))
    return model, steps, params


def _eval_logits(model, X):
    import torch

    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    with torch.no_grad():
        return model(xt).numpy()


def _dense_logloss(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def _dense_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    return {
        "accuracy": float((logits.argmax(axis=1) == y).mean()),
        "bce": _dense_logloss(logits, y),
    }


def _dense_warmup(hidden, lr):
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    torch.set_num_threads(DENSE_THREADS)
    in_dim = DEFAULT_D + DEFAULT_ROLES
    model = nn.Linear(in_dim, 12) if hidden is None else nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 12)
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.zeros((DENSE_BATCH, in_dim))
    y = torch.zeros(DENSE_BATCH, dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    opt.step()


def _median_measure(measured_list: list[dict]) -> dict:
    out: dict = {}
    for key in (
        "wall_seconds", "cpu_seconds", "peak_sampled_rss_bytes",
        "rss_start_bytes", "rss_end_bytes", "rss_delta_bytes",
        "process_peak_working_set_bytes",
    ):
        vals = [m.get(key) for m in measured_list if m.get(key) is not None]
        if not vals:
            out[key] = None
        elif key in ("wall_seconds", "cpu_seconds"):
            out[key] = float(statistics.median(vals))
        else:
            out[key] = int(statistics.median(vals))
    peaks = [m.get("process_peak_working_set_bytes") for m in measured_list
             if m.get("process_peak_working_set_bytes") is not None]
    if peaks:
        out["process_peak_working_set_bytes"] = int(max(peaks))
    out["sampling_method"] = measured_list[-1].get("sampling_method")
    return out


def _mean_sd(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "n": int(len(a)),
    }


def _child(model_name: str, seed: int, cfg: dict | None) -> dict:
    task = make_rvsee_task(seed)
    n_train, n_test = len(task["Xtr"]), len(task["Xte"])
    yte = task["yte"]
    if model_name == "rvsee":
        role_bits, filler_bits = task["role_bits"], task["filler_bits"]
        # Warm up packing/prediction paths outside the measured window.
        rp, fp = pack_codebook(role_bits, filler_bits)
        rvsee_predict(task["test_bundles_packed"][:16], task["test_query_roles"][:16], rp, fp)
        train_repeats, eval_repeats = [], []
        pred = None
        for _ in range(N_TIMING_TRIALS):
            (rp, fp), tm = measure_call(
                lambda: pack_codebook(role_bits, filler_bits)
            )
            train_repeats.append(tm)
            pred, em = measure_call(
                lambda: rvsee_predict(
                    task["test_bundles_packed"], task["test_query_roles"], rp, fp
                )
            )
            eval_repeats.append(em)
        train_meas, eval_meas = _median_measure(train_repeats), _median_measure(eval_repeats)
        params = rvsee_param_words(rp, fp)
        model_bytes = rvsee_model_bytes(rp, fp)
        logical = {
            "logical_forward_macs": 0,
            "logical_update_writes": 0,
            "parameters": params,
            "model_bytes": model_bytes,
            "training_examples": 0,
            "training_data_bytes": 0,
        }
        notes = {
            "parameters": "packed uint64 codebook words (R+F) x (D/64); bits are not counted as float params",
            "model_bytes": "packed codebook bytes (1152)",
            "logical_forward_macs": "no training forward pass (codebook generated/packed only)",
            "logical_update_writes": "no fitted weights (codebook packing only)",
            "training_examples": "no training scenes used by the candidate",
            "inference_logical_bit_ops_per_query": int(DEFAULT_D + DEFAULT_FILLERS * DEFAULT_D),
            "inference_logical_bit_ops_total": int(n_test * (DEFAULT_D + DEFAULT_FILLERS * DEFAULT_D)),
            "unpacking_included_in_timing": True,
        }
        acc = float((pred[0] == yte).mean())
        cap = {"accuracy": acc, "n_train": n_train, "n_test": n_test}
    else:
        hidden, lr, epochs = cfg["hidden"], cfg["lr"], cfg["epochs"]
        import torch

        _dense_warmup(hidden, lr)
        xte_t = torch.from_numpy(np.ascontiguousarray(task["Xte"], dtype=np.float32))
        train_repeats, eval_repeats = [], []
        logits, steps, params = None, 0, 0
        for _ in range(N_TIMING_TRIALS):
            (model, steps, params), tm = measure_call(
                lambda: _dense_fit(task["Xtr"], task["ytr"], hidden, lr, epochs, seed)
            )
            train_repeats.append(tm)

            def _eval():
                model.eval()
                with torch.no_grad():
                    return model(xte_t).numpy()

            logits, em = measure_call(_eval)
            eval_repeats.append(em)
        train_meas, eval_meas = _median_measure(train_repeats), _median_measure(eval_repeats)
        per_sample_fwd = (DEFAULT_D + DEFAULT_ROLES) * (12 if hidden is None else hidden) + (
            0 if hidden is None else hidden * 12
        )
        logical = {
            "logical_forward_macs": int(n_train * epochs * per_sample_fwd),
            "logical_update_writes": int(steps * params),
            "parameters": int(params),
            "model_bytes": int(params * 4),
            "training_examples": int(n_train * epochs),
            "training_data_bytes": int(task["Xtr"].nbytes + task["ytr"].nbytes),
        }
        notes = {
            "logical_forward_macs": "forward-only dense MACs over all training epochs; backward not included",
            "logical_update_writes": "optimizer steps x parameter values; Adam moment writes not included",
            "optimizer_steps": int(steps),
            "batch_size": DENSE_BATCH,
            "lr": lr,
            "epochs": epochs,
            "hidden": hidden,
        }
        dm = _dense_metrics(logits, yte)
        cap = {"accuracy": dm["accuracy"], "bce": dm["bce"], "n_train": n_train, "n_test": n_test}
    vector = build_resource_vector(
        training_measured=train_meas,
        inference_measured=eval_meas,
        inference_samples=n_test,
        logical=logical,
        environment=environment_info(),
        notes=notes,
    )
    return {
        "model": model_name,
        "seed": int(seed),
        "config": cfg,
        "capability": cap,
        "resources": vector,
        "raw_timing": {
            "training": train_meas,
            "inference": eval_meas,
            "training_repeats": train_repeats,
            "inference_repeats": eval_repeats,
            "timing_trials": N_TIMING_TRIALS,
            "notes": "median of 3 trials after unmeasured warm-up; shared-host wall times vary with load.",
        },
    }


def _dev_tune() -> dict:
    tasks = [(s, make_rvsee_task(s)) for s in SEEDS_DEV]
    cand = []
    for s, t in tasks:
        rp, fp = pack_codebook(t["role_bits"], t["filler_bits"])
        pred, _ = rvsee_predict(t["test_bundles_packed"], t["test_query_roles"], rp, fp)
        cand.append(float((pred == t["yte"]).mean()))
    dev_rows = []
    for cfg in DENSE_GRID:
        accs, bces, walls = [], [], []
        for s, t in tasks:
            model, steps, params = _dense_fit(t["Xtr"], t["ytr"], cfg["hidden"], cfg["lr"], cfg["epochs"], s)
            logits = _eval_logits(model, t["Xte"])
            m = _dense_metrics(logits, t["yte"])
            accs.append(m["accuracy"])
            bces.append(m["bce"])
            walls.append(0.0)
        row = {
            **cfg,
            "mean_dev_accuracy": float(np.mean(accs)),
            "sd_dev_accuracy": float(np.std(accs, ddof=1)),
            "mean_dev_bce": float(np.mean(bces)),
        }
        dev_rows.append(row)
        print(f"dev hidden={cfg['hidden']} lr={cfg['lr']} epochs={cfg['epochs']}: acc={row['mean_dev_accuracy']:.4f} bce={row['mean_dev_bce']:.4f}", flush=True)
    selected = {}
    for fam, hidden in (("dense_linear", None), ("dense_mlp64", 64)):
        rows = [r for r in dev_rows if r["hidden"] == hidden]
        best = max(rows, key=lambda r: (r["mean_dev_accuracy"], -r["mean_dev_bce"]))
        selected[fam] = {"hidden": best["hidden"], "lr": best["lr"], "epochs": best["epochs"],
                         "mean_dev_accuracy": best["mean_dev_accuracy"], "mean_dev_bce": best["mean_dev_bce"]}
    best_fam = max(selected, key=lambda f: (selected[f]["mean_dev_accuracy"], -selected[f]["mean_dev_bce"]))
    return {
        "candidate_rvsee": {"hyperparameters": "none (fixed codebook)", "mean_dev_accuracy": float(np.mean(cand)),
                            "dev_accuracies": cand},
        "dense_grid": dev_rows,
        "selected": selected,
        "selected_best_family_by_dev": best_fam,
    }


def _summarize(records: list[dict], models: list[str]) -> dict:
    out = {}
    for m in models:
        recs = [r for r in records if r["model"] == m]
        caps = {}
        for key in ("accuracy", "bce"):
            vals = [r["capability"][key] for r in recs if key in r["capability"]]
            if vals:
                caps[key] = _mean_sd(vals)
        res = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            if all(v is not None for v in vals):
                res[axis] = _mean_sd([float(v) for v in vals])
            else:
                res[axis] = None
        out[m] = {"n_seeds": len(recs), "capability": caps, "resources": res}
    return out


def _paired_ratios(records: list[dict], cand: str, base: str) -> dict:
    key = {(r["model"], r["seed"]): r for r in records}
    out = {}
    for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
        ratios = []
        for s in SEEDS_HELD:
            c = key[(cand, s)]["resources"].get(axis)
            b = key[(base, s)]["resources"].get(axis)
            if c is not None and b is not None and b > 0:
                ratios.append(float(c) / float(b))
            elif c is not None and b is not None and b == 0:
                ratios.append(1.0 if c == 0 else float("inf"))
        out[axis] = _mean_sd(ratios) if ratios else None
    return out


def _mean_vector(summary_model: dict) -> dict:
    vec = {}
    for axis in RESOURCE_AXES:
        entry = summary_model["resources"].get(axis)
        vec[axis] = None if entry is None else entry["mean"]
    return vec


def _stage1_verdict(summary: dict, records: list[dict], best_base: str, primary: str) -> dict:
    cap_ok = (
        summary["rvsee"]["capability"]["accuracy"]["mean"]
        >= summary[best_base]["capability"]["accuracy"]["mean"] - CAPABILITY_TOL
    )
    primary_ratios = _paired_ratios(records, "rvsee", primary)
    gate = evaluate_resource_gate(
        _mean_vector(summary[primary]),
        _mean_vector(summary["rvsee"]),
        capability_ok=cap_ok,
        capability_notes={"primary_metric": "accuracy", "tolerance_abs": CAPABILITY_TOL,
                          "best_baseline": best_base, "primary_comparator": primary},
    )
    physical = ["training_wall_seconds", "training_cpu_seconds", "training_peak_rss_bytes",
                "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample"]
    timing = {"training_wall_seconds", "training_cpu_seconds",
              "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample"}
    ratio_vals = {a: (None if primary_ratios[a] is None else primary_ratios[a]["mean"])
                  for a in RESOURCE_AXES + DIAGNOSTIC_FIELDS}
    measured_axes = [a for a in RESOURCE_AXES if ratio_vals[a] is not None]
    physical_reductions = {a: ratio_vals[a] for a in physical if ratio_vals[a] is not None}
    big_reduction = any(v <= 1.0 / 1.5 for v in physical_reductions.values())
    worse = []
    for a in measured_axes:
        r = ratio_vals[a]
        limit = 1.10 if a in timing else 1.0
        if r is not None and r > limit + 1e-12:
            worse.append({"axis": a, "ratio": r, "limit": limit})
    survives = bool(cap_ok and big_reduction and not worse)
    if not cap_ok:
        status = "killed_capability_parity_failed"
    elif survives:
        status = "survives_stage1_screen_energy_unmeasured"
    else:
        status = "killed_stage1_resource_rule"
    return {
        "capability_ok": bool(cap_ok),
        "best_baseline_by_heldout": best_base,
        "primary_comparator": primary,
        "primary_ratios": ratio_vals,
        "physical_axes": physical_reductions,
        "has_1.5x_physical_reduction": bool(big_reduction),
        "axes_worse_than_limit": worse,
        "survives_stage1_rule": survives,
        "status": status,
        "gate_report": gate,
        "note": "Stage 1 screen only. Energy unmeasured blocks a full gate pass. A survivor still requires Stage 2 scaling.",
    }


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        model_name, seed = sys.argv[2], int(sys.argv[3])
        cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
        print(MARKER + json.dumps(_child(model_name, seed, cfg)))
        return

    dev = _dev_tune()
    sel = dev["selected"]
    print("selected:", json.dumps(sel), flush=True)
    script = str(Path(__file__).resolve())
    records = []
    for m in ("rvsee", "dense_linear", "dense_mlp64"):
        for s in SEEDS_HELD:
            cfg = None if m == "rvsee" else {"hidden": sel[m]["hidden"], "lr": sel[m]["lr"], "epochs": sel[m]["epochs"]}
            proc = subprocess.run(
                [sys.executable, script, "--child", m, str(s), json.dumps(cfg)],
                capture_output=True, text=True, timeout=600,
            )
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"child failed {m} seed {s}")
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
            if not lines:
                print(proc.stdout)
                raise SystemExit(f"no marker {m} {s}")
            rec = json.loads(lines[-1][len(MARKER):])
            records.append(rec)
            rv = rec["resources"]
            print(
                f"{m:12s} seed {s}: acc={rec['capability']['accuracy']:.4f} "
                f"train_wall={rv['training_wall_seconds']:.5f}s "
                f"infer_us={rv['inference_wall_seconds_per_sample']*1e6:.2f} "
                f"rss={rv['training_peak_rss_bytes']}", flush=True,
            )
    models = ["rvsee", "dense_linear", "dense_mlp64"]
    summary = _summarize(records, models)
    best_base = max(models[1:], key=lambda m: summary[m]["capability"]["accuracy"]["mean"])
    # primary comparator: best capability; if another baseline within 0.01, lower model_bytes
    b_acc = summary[best_base]["capability"]["accuracy"]["mean"]
    tied = [m for m in models[1:] if b_acc - summary[m]["capability"]["accuracy"]["mean"] <= CAPABILITY_TOL]
    primary = min(tied, key=lambda m: summary[m]["resources"]["model_bytes"]["mean"])
    verdict = _stage1_verdict(summary, records, best_base, primary)
    payload = {
        "experiment": "H05_RVSEE_stage1_screen",
        "protocol": "docs/STAGE1_PROTOCOL.md",
        "config": {
            "task": "RVSEE-1 compositional role-filler retrieval (bit-packed binary hypervectors)",
            "D": DEFAULT_D, "R": DEFAULT_ROLES, "F": DEFAULT_FILLERS, "K": DEFAULT_K,
            "seeds_dev": SEEDS_DEV, "seeds_held": SEEDS_HELD,
            "n_train_scenes": 3000, "n_test_scenes": 600,
            "dev_selection": dev,
            "dense_threads": DENSE_THREADS, "dense_batch": DENSE_BATCH,
            "timing_trials": N_TIMING_TRIALS,
            "capability_tolerance_abs": CAPABILITY_TOL,
            "measurement": "isolated child per model x held-out seed; unmeasured warm-up then median of 3 training/inference trials; RSS sampled every 5 ms; energy not instrumented; shared host.",
        },
        "environment": environment_info(),
        "records": records,
        "summary": summary,
        "ratios": {f"rvsee_vs_{m}": _paired_ratios(records, "rvsee", m) for m in models[1:]},
        "verdict": verdict,
    }
    out = ROOT / "results" / "h05_rvsee_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)
    print("verdict:", verdict["status"], "primary", primary, "ratios", {k: (None if v is None else round(v, 3)) for k, v in verdict["primary_ratios"].items()})


if __name__ == "__main__":
    main()
