"""R0: Calibrate the resource-complete harness on the E6 natural eventized task.

This is Stage 0 of Cycle 3 (see docs/CYCLE3_PLAN.md): it profiles the existing
PG-PAN local learner and the two tuned dense E6 baselines with physical
resource measurements (wall, CPU, sampled RSS) alongside logical counters and
capability metrics. It does NOT test a new architecture and makes no claim
toward the 80% target.

Each (model, seed) run is executed in an isolated child process so the OS
working-set high-water mark is meaningful and memory measurements do not leak
between models. Held-out seeds 601-605 match E6; local eta=.05 theta=.05 and
dense batch=8 lr=.03 are the E6 dev-selected settings.

Output: results/r0_resource_profile.json
"""
from __future__ import annotations

import json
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
    measure_call,
)

SEEDS = [601, 602, 603, 604, 605]
MODELS = ["pgpan_local", "dense_linear", "dense_mlp64"]
LOCAL_ETA = 0.05
LOCAL_THETA = 0.05
DENSE_BATCH = 8
DENSE_LR = 0.03
DENSE_EPOCHS = 1
DENSE_THREADS = 2
N_TIMING_TRIALS = 3
MARKER = "RESULT_JSON:"


def _dense_warmup(hidden) -> None:
    """Warm up torch kernels/thread pool outside the timed training window."""
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    torch.set_num_threads(DENSE_THREADS)
    D = 128
    if hidden is None:
        model = nn.Linear(D, D)
    else:
        model = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, D))
    opt = torch.optim.Adam(model.parameters(), lr=DENSE_LR)
    x = torch.zeros((DENSE_BATCH, D), dtype=torch.float32)
    y = torch.zeros((DENSE_BATCH, D), dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    opt.step()


def _median_measure(measured_list: list[dict]) -> dict:
    """Median across repeated timing trials (memory fields: median/max)."""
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
    # process high-water mark only increases; report the final value
    peaks = [m.get("process_peak_working_set_bytes") for m in measured_list
             if m.get("process_peak_working_set_bytes") is not None]
    if peaks:
        out["process_peak_working_set_bytes"] = int(max(peaks))
    out["sampling_method"] = measured_list[-1].get("sampling_method")
    return out


def _dense_fit(Xtr, Ytr, hidden, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(DENSE_THREADS)
    D = Xtr.shape[1]
    if hidden is None:
        model = nn.Linear(D, D)
    else:
        model = nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, D))
    opt = torch.optim.Adam(model.parameters(), lr=DENSE_LR)
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    ytr = torch.from_numpy(np.ascontiguousarray(Ytr, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    n = len(xtr)
    steps = 0
    for _ in range(DENSE_EPOCHS):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start:start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, ytr[idx])
            loss.backward()
            opt.step()
            steps += 1
    return model, steps


def _child(model_name: str, seed: int) -> dict:
    """Run one (model, seed) inside this process and return a record."""
    import run_e6_natural as e6
    from freefall_origin.metrics import bce_from_logits, binary_metrics
    from freefall_origin.pgpan import predict_logits, run_local_delta

    bundle = e6.load_eventized_digits()
    Xtr, Ytr, Xte, Yte, _, _ = e6.make_data(seed, bundle)
    n_train, D = Xtr.shape
    n_test = len(Xte)

    if model_name == "pgpan_local":
        # Warm up NumPy paths on a tiny slice outside the measured window.
        run_local_delta(Xtr[:32], Ytr[:32], D=D, eta=LOCAL_ETA, theta=LOCAL_THETA)
        train_meas_repeats = []
        eval_meas_repeats = []
        res = None
        z = None
        for _ in range(N_TIMING_TRIALS):
            res, tm = measure_call(
                lambda: run_local_delta(Xtr, Ytr, D=D, eta=LOCAL_ETA, theta=LOCAL_THETA)
            )
            train_meas_repeats.append(tm)
            W, b = res["W"], res["b"]
            z, em = measure_call(lambda: predict_logits(Xte, W, b))
            eval_meas_repeats.append(em)
        train_meas = _median_measure(train_meas_repeats)
        eval_meas = _median_measure(eval_meas_repeats)
        totals = res["totals"]
        params = int(W.size + b.size)
        logical = {
            "logical_forward_macs": int(totals["forward_macs"]),
            "logical_update_writes": int(totals["edge_updates"] + totals["gate_updates"]),
            "parameters": params,
            "model_bytes": int(W.nbytes + b.nbytes),
            "training_examples": int(n_train),
            "training_data_bytes": int(Xtr.nbytes + Ytr.nbytes),
        }
        notes = {
            "logical_forward_macs": "active-input forward MACs (excludes output eval/update overhead)",
            "logical_update_writes": "edge_updates + gate_updates; edge writes reported separately",
            "edge_updates": int(totals["edge_updates"]),
            "gate_updates": int(totals["gate_updates"]),
            "error_rows": int(totals["error_rows"]),
            "dense_forward_macs_eq": int(totals["dense_forward_macs_eq"]),
            "inner_wall_seconds": float(totals["wall_seconds"]),
        }
    else:
        hidden = None if model_name == "dense_linear" else 64
        import torch  # import before the timed region

        _dense_warmup(hidden)
        xte = torch.from_numpy(np.ascontiguousarray(Xte, dtype=np.float32))
        train_meas_repeats = []
        eval_meas_repeats = []
        model = None
        steps = 0
        z = None
        for _ in range(N_TIMING_TRIALS):
            (model, steps), tm = measure_call(
                lambda: _dense_fit(Xtr, Ytr, hidden=hidden, seed=seed)
            )
            train_meas_repeats.append(tm)

            def _eval():
                model.eval()
                with torch.no_grad():
                    return model(xte).numpy()

            z, em = measure_call(_eval)
            eval_meas_repeats.append(em)
        train_meas = _median_measure(train_meas_repeats)
        eval_meas = _median_measure(eval_meas_repeats)
        params = int(sum(p.numel() for p in model.parameters()))
        per_sample_forward = int(D * D if hidden is None else D * hidden + hidden * D)
        logical = {
            "logical_forward_macs": int(n_train * per_sample_forward),
            "logical_update_writes": int(steps * params),
            "parameters": params,
            "model_bytes": int(params * 4),
            "training_examples": int(n_train),
            "training_data_bytes": int(Xtr.nbytes + Ytr.nbytes),
        }
        notes = {
            "logical_forward_macs": "forward-only dense MACs over one training pass",
            "logical_update_writes": "optimizer steps x parameter values; Adam moment writes not included",
            "optimizer_steps": int(steps),
            "batch_size": DENSE_BATCH,
            "lr": DENSE_LR,
            "epochs": DENSE_EPOCHS,
        }

    metrics = binary_metrics(z, Yte)
    metrics["bce"] = bce_from_logits(z, Yte)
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
        "capability": {
            "f1": float(metrics["f1"]),
            "pattern_acc": float(metrics["pattern_acc"]),
            "bce": float(metrics["bce"]),
            "n_train": int(n_train),
            "n_test": int(n_test),
        },
        "resources": vector,
        "raw_timing": {
            "training": train_meas,
            "inference": eval_meas,
            "training_repeats": train_meas_repeats,
            "inference_repeats": eval_meas_repeats,
            "timing_trials": N_TIMING_TRIALS,
            "notes": "median of repeated trials after an unmeasured warm-up; wall time on a shared host varies with load.",
        },
    }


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


def _aggregate(records: list[dict]) -> dict:
    summary = {}
    by_model: dict[str, list[dict]] = {}
    for rec in records:
        by_model.setdefault(rec["model"], []).append(rec)
    for model, recs in by_model.items():
        cap = {}
        for key in ("f1", "pattern_acc", "bce"):
            cap[key] = _mean_sd([r["capability"][key] for r in recs])
        res = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            if all(v is not None for v in vals):
                res[axis] = _mean_sd([float(v) for v in vals])
            else:
                res[axis] = None
        summary[model] = {"capability": cap, "resources": res}
    return summary


def _ratios(records: list[dict], candidate: str, baseline: str) -> dict:
    """Per-axis mean of per-seed candidate/baseline ratios."""
    by_key = {(r["model"], r["seed"]): r for r in records}
    out = {}
    for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
        ratios = []
        for seed in SEEDS:
            c = by_key[(candidate, seed)]["resources"].get(axis)
            b = by_key[(baseline, seed)]["resources"].get(axis)
            if c is not None and b is not None and b > 0:
                ratios.append(float(c) / float(b))
        out[axis] = _mean_sd(ratios) if ratios else None
    return out


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        model_name, seed = sys.argv[2], int(sys.argv[3])
        rec = _child(model_name, seed)
        print(MARKER + json.dumps(rec))
        return

    script = str(Path(__file__).resolve())
    records = []
    for model_name in MODELS:
        for seed in SEEDS:
            proc = subprocess.run(
                [sys.executable, script, "--child", model_name, str(seed)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"child failed: {model_name} seed {seed}")
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
            if not lines:
                print(proc.stdout)
                raise SystemExit(f"no result marker from {model_name} seed {seed}")
            rec = json.loads(lines[-1][len(MARKER):])
            records.append(rec)
            rv = rec["resources"]
            cap = rec["capability"]
            print(
                f"{model_name:12s} seed {seed}: F1={cap['f1']:.4f} PA={cap['pattern_acc']:.4f} "
                f"train_wall={rv['training_wall_seconds']:.4f}s "
                f"train_rss={rv['training_peak_rss_bytes']} "
                f"proc_peak={rv['process_peak_working_set_bytes']}",
                flush=True,
            )

    summary = _aggregate(records)
    ratios_mlp = {
        "pgpan_local_vs_dense_mlp64": _ratios(records, "pgpan_local", "dense_mlp64"),
        "dense_linear_vs_dense_mlp64": _ratios(records, "dense_linear", "dense_mlp64"),
    }
    payload = {
        "experiment": "R0_resource_profile_E6_baseline",
        "config": {
            "seeds": SEEDS,
            "models": MODELS,
            "task": "E6 natural eventized digits (sklearn load_digits, 16-of-128 events, 8-of-128 class codes)",
            "local": {"eta": LOCAL_ETA, "theta": LOCAL_THETA},
            "dense": {"batch_size": DENSE_BATCH, "lr": DENSE_LR, "epochs": DENSE_EPOCHS,
                      "threads": DENSE_THREADS},
            "timing_trials": N_TIMING_TRIALS,
            "measurement": "one isolated child process per model x seed; unmeasured warm-up then median of 3 training/inference trials; wall/CPU via perf_counter/process_time; RSS sampled every 5 ms via psutil; energy not instrumented; data loading/imports occur before training monitor starts. Host is not an isolated benchmark machine; wall times vary with system load.",
            "protocol_note": "Cycle 3 Stage 0 harness calibration, not a new architecture or capability test. Reuses E6 held-out seeds 601-605 and E6 dev-selected hyperparameters. Logical counters are self-reported and not physically equivalent across stacks. Unmeasured energy axes block a full gate PASS.",
        },
        "environment": environment_info(),
        "records": records,
        "summary": summary,
        "ratios": ratios_mlp,
    }
    out = ROOT / "results" / "r0_resource_profile.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
