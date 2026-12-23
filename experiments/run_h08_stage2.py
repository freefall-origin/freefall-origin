"""H08 Stage 2 RHEM-F scaling, noise-robustness, and varied-timing script.

Protocol: docs/STAGE2_PROTOCOL_H08.md (pre-registered before held-out runs).
Dev seeds 30-32; fresh held-out seeds 721-725.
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
from freefall_origin.metrics import bce_from_logits, binary_metrics
from freefall_origin.rhem2 import (
    make_prec2_task,
    fit_rhem2,
    predict_rhem2,
    rhem2_resource_counts,
)
from freefall_origin.resources import (
    DIAGNOSTIC_FIELDS,
    RESOURCE_AXES,
    build_resource_vector,
    environment_info,
    evaluate_resource_gate,
    measure_call,
)

SEEDS_DEV = [30, 31, 32]
SEEDS_HELD = [721, 722, 723, 724, 725]
DENSE_BATCH = 64
DENSE_THREADS = 2
N_TIMING_TRIALS = 3
CAPABILITY_TOL = 0.01
MARKER = "RESULT_JSON:"
MODELS = ["rhem2", "dense_linear_cb", "dense_mlp64_cb"]
DENSE_FAMILIES = ["dense_linear_cb", "dense_mlp64_cb"]
DENSE_HIDDEN = 64
DENSE_GRID = [{"lr": lr, "epochs": ep} for lr in (0.003, 0.01) for ep in (8, 16)]

_S0 = {"C": 12, "D": 64, "S": 4, "T": 4, "n_events": 4, "noise": {"mode": "none", "p": 0.0}}
_S1 = {"C": 24, "D": 128, "S": 8, "T": 4, "n_events": 4, "noise": {"mode": "none", "p": 0.0}}
_S2 = {"C": 32, "D": 128, "S": 8, "T": 6, "n_events": 6, "noise": {"mode": "none", "p": 0.0}}
_V8 = {"C": 12, "D": 64, "S": 4, "T": 8, "n_events": 4, "noise": {"mode": "none", "p": 0.0}}
CONDITIONS = [
    {"id": "clean_S0", "group": "scaling", **_S0},
    {"id": "clean_S1", "group": "scaling", **_S1},
    {"id": "clean_S2", "group": "scaling", **_S2},
    {"id": "noise_flip03_S0", "group": "noise", **_S0, "noise": {"mode": "flip", "p": 0.03}},
    {"id": "noise_flip05_S0", "group": "noise", **_S0, "noise": {"mode": "flip", "p": 0.05}},
    {"id": "noise_erase50_S0", "group": "noise", **_S0, "noise": {"mode": "erase", "p": 0.50}},
    {"id": "noise_erase75_S0", "group": "noise", **_S0, "noise": {"mode": "erase", "p": 0.75}},
    {"id": "varied_t8_S0", "group": "varied", **_V8},
]
COND_BY_ID = {c["id"]: c for c in CONDITIONS}


def _make_task(cond: dict, seed: int, *, n_train: int = 2000, n_test: int = 400) -> dict:
    return make_prec2_task(
        seed, C=cond["C"], D=cond["D"], S=cond["S"], T=cond["T"],
        n_events=cond["n_events"], noise=cond["noise"], n_train=n_train, n_test=n_test,
    )


def _make_dense(kind: str, c: int, d: int, t: int, hidden: int = DENSE_HIDDEN):
    import torch
    import torch.nn as nn

    class CBDense(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("codebook", torch.zeros(c, d))
            fdim = t * c + t
            if kind == "dense_linear_cb":
                self.net = nn.Linear(fdim, d)
            else:
                self.net = nn.Sequential(nn.Linear(fdim, hidden), nn.ReLU(), nn.Linear(hidden, d))

        def forward(self, events, query):
            sim = events @ self.codebook.T
            x = torch.cat([sim.reshape(len(events), -1), query], dim=1)
            return self.net(x)

    return CBDense()


def _dense_fit(kind: str, task: dict, lr: float, epochs: int, seed: int, hidden: int = DENSE_HIDDEN):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(DENSE_THREADS)
    c, d, t = task["C"], task["D"], task["T"]
    model = _make_dense(kind, c, d, t, hidden)
    model.codebook.copy_(torch.from_numpy(np.ascontiguousarray(task["codewords"], dtype=np.float32)))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    ev = torch.from_numpy(task["train"]["events"])
    qu = torch.from_numpy(task["train"]["query"])
    y = torch.from_numpy(task["train"]["Y"])
    gen = torch.Generator().manual_seed(seed)
    n = len(ev)
    steps = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start:start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(ev[idx], qu[idx])
            loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            steps += 1
    params = int(sum(p.numel() for p in model.parameters()))
    return model, steps, params


def _dense_logits(model, task: dict):
    import torch
    model.eval()
    with torch.no_grad():
        return model(
            torch.from_numpy(task["test"]["events"]),
            torch.from_numpy(task["test"]["query"]),
        ).numpy()


def _dense_warmup(kind: str, c: int, d: int, t: int, lr: float, hidden: int = DENSE_HIDDEN):
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(DENSE_THREADS)
    model = _make_dense(kind, c, d, t, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ev = torch.zeros((8, t, d))
    qu = torch.zeros((8, t))
    qu[:, 0] = 1.0
    logits = model(ev, qu)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def _metrics(z: np.ndarray, Y: np.ndarray) -> dict:
    m = binary_metrics(z, Y)
    m["bce"] = bce_from_logits(z, Y)
    return m


def _median_measure(ms):
    out = {}
    for key in ("wall_seconds", "cpu_seconds", "peak_sampled_rss_bytes", "rss_start_bytes",
                "rss_end_bytes", "rss_delta_bytes", "process_peak_working_set_bytes"):
        vals = [m.get(key) for m in ms if m.get(key) is not None]
        if not vals:
            out[key] = None
        elif key in ("wall_seconds", "cpu_seconds"):
            out[key] = float(statistics.median(vals))
        else:
            out[key] = int(statistics.median(vals))
    peaks = [m.get("process_peak_working_set_bytes") for m in ms if m.get("process_peak_working_set_bytes") is not None]
    if peaks:
        out["process_peak_working_set_bytes"] = int(max(peaks))
    out["sampling_method"] = ms[-1].get("sampling_method")
    return out


def _mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(a.mean()), "median": float(np.median(a)),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()), "max": float(a.max()), "n": int(len(a)),
    }


def _child(model_name: str, cond_id: str, seed: int, cfg: dict) -> dict:
    cond = COND_BY_ID[cond_id]
    task = _make_task(cond, seed)
    n_train, n_test = len(task["train"]["events"]), len(task["test"]["events"])
    Yte = task["test"]["Y"]
    if model_name == "rhem2":
        m0 = fit_rhem2(task, seed)
        predict_rhem2(m0, task["test"]["events"][:16], task["test"]["query"][:16])
        train_rep, eval_rep, model, z = [], [], None, None
        for _ in range(N_TIMING_TRIALS):
            model, tm = measure_call(lambda: fit_rhem2(task, seed))
            train_rep.append(tm)
            z, em = measure_call(lambda: predict_rhem2(model, task["test"]["events"], task["test"]["query"]))
            eval_rep.append(em)
        rc = rhem2_resource_counts(model, task)
        logical = {k: rc[k] for k in ("logical_forward_macs", "logical_update_writes", "parameters",
                                       "model_bytes", "training_examples", "training_data_bytes")}
        notes = dict(rc["notes"])
        notes.update({"phase_seed_formula": "9_180_000 + seed", "B": 4, "T": task["T"],
                      "C": task["C"], "D": task["D"], "S": task["S"]})
    else:
        lr, epochs = cfg["lr"], cfg["epochs"]
        c, d, t = task["C"], task["D"], task["T"]
        _dense_warmup(model_name, c, d, t, lr)
        train_rep, eval_rep, model, steps, params, z = [], [], None, 0, 0, None
        for _ in range(N_TIMING_TRIALS):
            (model, steps, params), tm = measure_call(lambda: _dense_fit(model_name, task, lr, epochs, seed))
            train_rep.append(tm)
            z, em = measure_call(lambda: _dense_logits(model, task))
            eval_rep.append(em)
        fdim = t * c + t
        if model_name == "dense_linear_cb":
            per_sample = t * d * c + fdim * d
        else:
            per_sample = t * d * c + fdim * DENSE_HIDDEN + DENSE_HIDDEN * d
        train_data_bytes = int(task["train"]["events"].nbytes + task["train"]["query"].nbytes +
                               task["codewords"].nbytes + task["train"]["Y"].nbytes)
        logical = {
            "logical_forward_macs": int(n_train * epochs * per_sample),
            "logical_update_writes": int(steps * params),
            "parameters": int(params),
            "model_bytes": int(params * 4),
            "training_examples": int(n_train * epochs),
            "training_data_bytes": train_data_bytes,
        }
        notes = {
            "logical_forward_macs": "forward-only dense MACs over all epochs incl. codebook projection; backward not included",
            "logical_update_writes": "optimizer steps x parameter values; Adam moments not included",
            "optimizer_steps": int(steps), "batch_size": DENSE_BATCH, "lr": lr, "epochs": epochs,
            "hidden": (None if model_name == "dense_linear_cb" else DENSE_HIDDEN),
            "kind": model_name,
            "codebook_access": "task codebook similarities computed inside timed training/inference; codebook provided fixed (not counted in trainable parameters)",
            "codebook_projection_included_in_timing": True,
        }
    train_meas, eval_meas = _median_measure(train_rep), _median_measure(eval_rep)
    vec = build_resource_vector(
        training_measured=train_meas, inference_measured=eval_meas, inference_samples=n_test,
        logical=logical, environment=environment_info(), notes=notes,
    )
    mm = _metrics(z, Yte)
    return {
        "model": model_name, "condition": cond_id, "group": cond["group"], "seed": int(seed),
        "config": cfg, "task_shape": {"C": task["C"], "D": task["D"], "S": task["S"],
                                       "T": task["T"], "n_events": task["n_events"], "noise": task["noise"]},
        "capability": {"f1": mm["f1"], "pattern_acc": mm["pattern_acc"], "bce": mm["bce"],
                       "n_train": n_train, "n_test": n_test},
        "resources": vec,
        "raw_timing": {"training": train_meas, "inference": eval_meas,
                       "training_repeats": train_rep, "inference_repeats": eval_rep,
                       "timing_trials": N_TIMING_TRIALS},
    }


def _dev_tune():
    selections = {}
    for cond in CONDITIONS:
        cid = cond["id"]
        tasks = [(s, _make_task(cond, s)) for s in SEEDS_DEV]
        rf, rp, rb = [], [], []
        for s, t in tasks:
            z = predict_rhem2(fit_rhem2(t, s), t["test"]["events"], t["test"]["query"])
            m = _metrics(z, t["test"]["Y"])
            rf.append(m["f1"]); rp.append(m["pattern_acc"]); rb.append(m["bce"])
        rhem_dev = {"mean_dev_f1": float(np.mean(rf)), "sd_dev_f1": float(np.std(rf, ddof=1)),
                    "mean_dev_pattern_acc": float(np.mean(rp)), "mean_dev_bce": float(np.mean(rb))}
        print(f"dev {cid:16s} rhem2 F1={rhem_dev['mean_dev_f1']:.4f} PA={rhem_dev['mean_dev_pattern_acc']:.4f} BCE={rhem_dev['mean_dev_bce']:.4f}", flush=True)
        selected = {"rhem2": {"B": 4}}
        grid_rows = []
        for kind in DENSE_FAMILIES:
            rows = []
            for cfg in DENSE_GRID:
                f1s, bces, pas = [], [], []
                for s, t in tasks:
                    model, steps, params = _dense_fit(kind, t, cfg["lr"], cfg["epochs"], s)
                    z = _dense_logits(model, t)
                    m = _metrics(z, t["test"]["Y"])
                    f1s.append(m["f1"]); bces.append(m["bce"]); pas.append(m["pattern_acc"])
                row = {**cfg, "mean_dev_f1": float(np.mean(f1s)), "sd_dev_f1": float(np.std(f1s, ddof=1)),
                       "mean_dev_pattern_acc": float(np.mean(pas)), "mean_dev_bce": float(np.mean(bces))}
                grid_rows.append({"family": kind, **row})
                rows.append(row)
                print(f"dev {cid:16s} {kind:16s} {cfg} F1={row['mean_dev_f1']:.4f} BCE={row['mean_dev_bce']:.4f}", flush=True)
            best = max(rows, key=lambda r: (r["mean_dev_f1"], -r["mean_dev_bce"]))
            selected[kind] = {"lr": best["lr"], "epochs": best["epochs"]}
        selections[cid] = {"rhem2_dev": rhem_dev, "selected": selected, "grid": grid_rows}
        print(f"dev selected {cid}: {json.dumps(selected)}", flush=True)
    return selections


def _summarize(records, cond_id, models):
    out = {}
    for m in models:
        recs = [r for r in records if r["condition"] == cond_id and r["model"] == m]
        cap = {k: _mean_sd([r["capability"][k] for r in recs]) for k in ("f1", "pattern_acc", "bce")}
        res = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            res[axis] = _mean_sd([float(v) for v in vals]) if all(v is not None for v in vals) else None
        out[m] = {"n_seeds": len(recs), "capability": cap, "resources": res}
    return out


def _paired_ratios(records, cond_id, cand, base):
    key = {(r["model"], r["seed"]): r for r in records if r["condition"] == cond_id}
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


def _mean_vector(sm):
    return {a: (None if sm["resources"].get(a) is None else sm["resources"][a]["mean"]) for a in RESOURCE_AXES}


def _condition_verdict(records, sm, cond_id):
    best_base = max(DENSE_FAMILIES, key=lambda m: sm[m]["capability"]["f1"]["mean"])
    bf1 = sm[best_base]["capability"]["f1"]["mean"]
    tied = [m for m in DENSE_FAMILIES if bf1 - sm[m]["capability"]["f1"]["mean"] <= CAPABILITY_TOL]
    primary = min(tied, key=lambda m: sm[m]["resources"]["model_bytes"]["mean"])
    cap_ok = sm["rhem2"]["capability"]["f1"]["mean"] >= bf1 - CAPABILITY_TOL
    pr = _paired_ratios(records, cond_id, "rhem2", primary)
    gate = evaluate_resource_gate(
        _mean_vector(sm[primary]), _mean_vector(sm["rhem2"]), capability_ok=cap_ok,
        capability_notes={"primary_metric": "f1", "tolerance_abs": CAPABILITY_TOL,
                          "best_baseline": best_base, "primary_comparator": primary},
    )
    physical = ["training_wall_seconds", "training_cpu_seconds", "training_peak_rss_bytes",
                "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample"]
    timing = {"training_wall_seconds", "training_cpu_seconds", "inference_wall_seconds_per_sample",
              "inference_cpu_seconds_per_sample"}
    rv = {a: (None if pr[a] is None else pr[a]["mean"]) for a in RESOURCE_AXES + DIAGNOSTIC_FIELDS}
    phys = {a: rv[a] for a in physical if rv[a] is not None}
    big = any(v <= 1.0 / 1.5 for v in phys.values())
    worse = [{"axis": a, "ratio": rv[a], "limit": 1.10 if a in timing else 1.0}
             for a in RESOURCE_AXES if rv[a] is not None and rv[a] > (1.10 if a in timing else 1.0) + 1e-12]
    return {
        "capability_ok": bool(cap_ok), "best_baseline_by_heldout": best_base, "primary_comparator": primary,
        "primary_comparator_f1": bf1, "rhem2_f1": sm["rhem2"]["capability"]["f1"]["mean"],
        "primary_ratios": rv, "physical_axes": phys, "has_1.5x_physical_reduction": bool(big),
        "axes_worse_than_limit": worse, "survives_stage1_rule": bool(cap_ok and big and not worse),
        "gate_report": gate,
        "note": "Stage 2 condition screen only; energy unmeasured blocks full gate pass.",
    }


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "--child":
        print(MARKER + json.dumps(_child(sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5]))))
        return
    dev = _dev_tune()
    print("dev tuning complete", flush=True)
    script = str(Path(__file__).resolve())
    records = []
    for cond in CONDITIONS:
        cid = cond["id"]
        sel = dev[cid]["selected"]
        for m in MODELS:
            for s in SEEDS_HELD:
                proc = subprocess.run(
                    [sys.executable, script, "--child", m, cid, str(s), json.dumps(sel[m])],
                    capture_output=True, text=True, timeout=1200,
                )
                if proc.returncode != 0:
                    print(proc.stdout)
                    print(proc.stderr, file=sys.stderr)
                    raise SystemExit(f"child failed {m} {cid} {s}")
                lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
                if not lines:
                    print(proc.stdout)
                    raise SystemExit(f"no marker {m} {cid} {s}")
                rec = json.loads(lines[-1][len(MARKER):])
                records.append(rec)
                rv = rec["resources"]
                print(f"{cid:16s} {m:16s} seed {s}: F1={rec['capability']['f1']:.4f} PA={rec['capability']['pattern_acc']:.4f} "
                      f"train={rv['training_wall_seconds']:.4f}s infer_us={rv['inference_wall_seconds_per_sample']*1e6:.2f} "
                      f"rss={rv['training_peak_rss_bytes']} bytes={rv['model_bytes']}", flush=True)
    summaries, verdicts, ratio_tables = {}, {}, {}
    for cond in CONDITIONS:
        cid = cond["id"]
        sm = _summarize(records, cid, MODELS)
        summaries[cid] = sm
        verdicts[cid] = _condition_verdict(records, sm, cid)
        ratio_tables[cid] = {f"rhem2_vs_{m}": _paired_ratios(records, cid, "rhem2", m) for m in DENSE_FAMILIES}
    failed_conditions = [cid for cid, v in verdicts.items() if not v["capability_ok"]]
    gate_statuses = {cid: verdicts[cid]["gate_report"]["status"] for cid in COND_BY_ID}
    if any(st == "fail" for st in gate_statuses.values()):
        strict_overall = "fail"
    elif all(st == "pass" for st in gate_statuses.values()):
        strict_overall = "pass"
    else:
        strict_overall = "incomplete"
    status = ("killed_stage2_capability_parity_failed" if failed_conditions
              else "survives_stage2_screen_energy_unmeasured")
    verdict = {
        "status": status,
        "failed_capability_conditions": failed_conditions,
        "conditions_passing_capability": [cid for cid in COND_BY_ID if cid not in failed_conditions],
        "strict_gate_overall": strict_overall,
        "strict_gate_by_condition": gate_statuses,
        "conditions_passing_stage1_resource_rule": [cid for cid, v in verdicts.items() if v["survives_stage1_rule"]],
        "condition_verdicts": verdicts,
        "note": ("Stage 2 capability screen: all 8 conditions must show parity within 0.01 F1. "
                 "Survival is not a full 80% gate pass (energy unmeasured) and not a frontier/strong-AI claim; "
                 "Stage 3 language/compiler work requires both Stage 2 survival and a broad resource result."),
    }
    payload = {
        "experiment": "H08_RHEM_stage2_scaling_noise_varied",
        "protocol": "docs/STAGE2_PROTOCOL_H08.md",
        "config": {
            "seeds_dev": SEEDS_DEV, "seeds_held": SEEDS_HELD, "conditions": CONDITIONS,
            "dev_selection": dev, "dense_grid": DENSE_GRID, "dense_batch": DENSE_BATCH,
            "dense_threads": DENSE_THREADS, "timing_trials": N_TIMING_TRIALS,
            "capability_tolerance_abs": CAPABILITY_TOL,
            "measurement": "isolated child per model x condition x held-out seed; unmeasured warm-up then median of 3 trials; RSS sampled every 5 ms; energy not instrumented; shared host; codebook projection inside timed train/inference for cb baselines.",
        },
        "environment": environment_info(),
        "records": records,
        "summary": summaries,
        "ratios": ratio_tables,
        "verdict": verdict,
    }
    out = ROOT / "results" / "h08_stage2_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)
    print("verdict:", status, "strict_gate:", strict_overall, "failed:", failed_conditions)


if __name__ == "__main__":
    main()
