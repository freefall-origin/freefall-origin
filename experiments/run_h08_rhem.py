"""H08 Stage 1 RHEM screening script (see docs/STAGE1_PROTOCOL_H08.md)."""
from __future__ import annotations
import json, statistics, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from freefall_origin.metrics import bce_from_logits, binary_metrics
from freefall_origin.prec import C as N_SYM, D, L, make_prec_task
from freefall_origin.rhem import fit_rhem, predict_rhem, rhem_resource_counts
from freefall_origin.resources import (DIAGNOSTIC_FIELDS, RESOURCE_AXES, build_resource_vector,
    environment_info, evaluate_resource_gate, measure_call)
SEEDS_DEV = [0, 1, 2]; SEEDS_HELD = [711, 712, 713, 714, 715]
DENSE_BATCH = 64; DENSE_THREADS = 2; N_TIMING_TRIALS = 3; CAPABILITY_TOL = 0.01
MARKER = "RESULT_JSON:"
MLP_GRID = [{"hidden": 64, "lr": lr, "epochs": ep} for lr in (0.003, 0.01) for ep in (8, 16)]
GRU_GRID = [{"hidden": h, "lr": lr, "epochs": ep} for h in (32, 64) for lr in (0.003, 0.01) for ep in (8, 16)]
MODELS = ["rhem", "dense_mlp64", "dense_mlp64_cb", "dense_gru"]


def _cb_features(ev, query, codebook):
    import torch
    sim = ev @ codebook.T
    return torch.cat([sim.reshape(len(ev), -1), query], dim=1)


def _make_dense(kind, hidden):
    import torch, torch.nn as nn
    if kind == "dense_mlp64":
        return nn.Sequential(nn.Linear(L * D + L, 64), nn.ReLU(), nn.Linear(64, D))
    if kind == "dense_mlp64_cb":
        return nn.Sequential(nn.Linear(L * N_SYM + L, 64), nn.ReLU(), nn.Linear(64, D))
    class GRUModel(nn.Module):
        def __init__(self, h):
            super().__init__()
            self.gru = nn.GRU(D, h, batch_first=True)
            self.head = nn.Linear(h + L, D)
        def forward(self, seq, query):
            out, _ = self.gru(seq)
            return self.head(torch.cat([out[:, -1, :], query], dim=1))
    return GRUModel(hidden)


def _dense_fit(kind, task, hidden, lr, epochs, seed):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(DENSE_THREADS)
    model = _make_dense(kind, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    if kind == "dense_mlp64":
        x = torch.from_numpy(task["train"]["Xflat"]); q = None
    elif kind == "dense_mlp64_cb":
        model._codebook = torch.from_numpy(np.ascontiguousarray(task["codewords"], dtype=np.float32))
        x = _cb_features(torch.from_numpy(task["train"]["events"]),
                         torch.from_numpy(task["train"]["query"]), model._codebook); q = None
    else:
        x = torch.from_numpy(task["train"]["seq"]); q = torch.from_numpy(task["train"]["query"])
    y = torch.from_numpy(task["train"]["Y"])
    gen = torch.Generator().manual_seed(seed); n = len(x); steps = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start:start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx]) if q is None else model(x[idx], q[idx])
            loss = loss_fn(logits, y[idx]); loss.backward(); opt.step(); steps += 1
    params = int(sum(p.numel() for p in model.parameters()))
    return model, steps, params


def _dense_logits(model, kind, task):
    import torch
    model.eval()
    with torch.no_grad():
        if kind == "dense_mlp64":
            return model(torch.from_numpy(task["test"]["Xflat"])).numpy()
        if kind == "dense_mlp64_cb":
            return model(_cb_features(torch.from_numpy(task["test"]["events"]),
                                      torch.from_numpy(task["test"]["query"]),
                                      model._codebook)).numpy()
        return model(torch.from_numpy(task["test"]["seq"]), torch.from_numpy(task["test"]["query"])).numpy()


def _metrics(z, Y):
    m = binary_metrics(z, Y); m["bce"] = bce_from_logits(z, Y); return m


def _dense_warmup(kind, hidden, lr):
    import torch
    torch.manual_seed(0); torch.set_num_threads(DENSE_THREADS)
    model = _make_dense(kind, hidden); opt = torch.optim.Adam(model.parameters(), lr=lr)
    if kind == "dense_mlp64":
        x = torch.zeros((8, L * D + L)); logits = model(x)
    elif kind == "dense_mlp64_cb":
        x = torch.zeros((8, L * N_SYM + L)); logits = model(x)
    else:
        x = torch.zeros((8, L + 8, D)); q = torch.zeros((8, L)); logits = model(x, q)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def _median_measure(ms):
    out = {}
    for key in ("wall_seconds", "cpu_seconds", "peak_sampled_rss_bytes", "rss_start_bytes",
                "rss_end_bytes", "rss_delta_bytes", "process_peak_working_set_bytes"):
        vals = [m.get(key) for m in ms if m.get(key) is not None]
        if not vals: out[key] = None
        elif key in ("wall_seconds", "cpu_seconds"): out[key] = float(statistics.median(vals))
        else: out[key] = int(statistics.median(vals))
    peaks = [m.get("process_peak_working_set_bytes") for m in ms if m.get("process_peak_working_set_bytes") is not None]
    if peaks: out["process_peak_working_set_bytes"] = int(max(peaks))
    out["sampling_method"] = ms[-1].get("sampling_method")
    return out


def _mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "n": int(len(a))}


def _child(model_name, seed, cfg):
    task = make_prec_task(seed)
    n_train, n_test = len(task["train"]["events"]), len(task["test"]["events"])
    Yte = task["test"]["Y"]
    if model_name == "rhem":
        m0 = fit_rhem(task, seed)
        predict_rhem(m0, task["test"]["events"][:16], task["test"]["query"][:16])
        train_rep, eval_rep, model, z = [], [], None, None
        for _ in range(N_TIMING_TRIALS):
            model, tm = measure_call(lambda: fit_rhem(task, seed))
            train_rep.append(tm)
            z, em = measure_call(lambda: predict_rhem(model, task["test"]["events"], task["test"]["query"]))
            eval_rep.append(em)
        rc = rhem_resource_counts(model, task)
        logical = {k: rc[k] for k in ("logical_forward_macs", "logical_update_writes", "parameters",
                                       "model_bytes", "training_examples", "training_data_bytes")}
        notes = dict(rc["notes"])
        notes.update({"channels": 4, "phase_seed_formula": "9_080_000 + seed", "spike_gain": 16.0, "spike_offset": 8.0})
    else:
        hidden, lr, epochs = cfg["hidden"], cfg["lr"], cfg["epochs"]
        import torch
        _dense_warmup(model_name, hidden, lr)
        train_rep, eval_rep, model, steps, params, z = [], [], None, 0, 0, None
        for _ in range(N_TIMING_TRIALS):
            (model, steps, params), tm = measure_call(lambda: _dense_fit(model_name, task, hidden, lr, epochs, seed))
            train_rep.append(tm)
            z, em = measure_call(lambda: _dense_logits(model, model_name, task))
            eval_rep.append(em)
        if model_name == "dense_mlp64":
            per_sample = L * D * 64 + 64 * 64
            train_data_bytes = int(task["train"]["Xflat"].nbytes + task["train"]["Y"].nbytes)
        elif model_name == "dense_mlp64_cb":
            per_sample = L * D * N_SYM + (L * N_SYM + L) * 64 + 64 * 64
            train_data_bytes = int(task["train"]["events"].nbytes + task["train"]["query"].nbytes +
                                   task["codewords"].nbytes + task["train"]["Y"].nbytes)
        else:
            per_sample = (L + 8) * 3 * (D * hidden + hidden * hidden) + (hidden + L) * D
            train_data_bytes = int(task["train"]["seq"].nbytes + task["train"]["query"].nbytes +
                                   task["train"]["Y"].nbytes)
        logical = {"logical_forward_macs": int(n_train * epochs * per_sample),
                   "logical_update_writes": int(steps * params), "parameters": int(params),
                   "model_bytes": int(params * 4), "training_examples": int(n_train * epochs),
                   "training_data_bytes": train_data_bytes}
        notes = {"logical_forward_macs": "forward-only dense MACs over all epochs; backward not included",
                 "logical_update_writes": "optimizer steps x parameter values; Adam moments not included",
                 "optimizer_steps": int(steps), "batch_size": DENSE_BATCH, "lr": lr, "epochs": epochs,
                 "hidden": hidden, "kind": model_name,
                 "codebook_access": ("task codebook similarities computed inside timed inference" if model_name == "dense_mlp64_cb" else "none (raw events/query only)")}
    train_meas, eval_meas = _median_measure(train_rep), _median_measure(eval_rep)
    vec = build_resource_vector(training_measured=train_meas, inference_measured=eval_meas,
        inference_samples=n_test, logical=logical, environment=environment_info(), notes=notes)
    mm = _metrics(z, Yte)
    return {"model": model_name, "seed": int(seed), "config": cfg,
            "capability": {"f1": mm["f1"], "pattern_acc": mm["pattern_acc"], "bce": mm["bce"],
                           "n_train": n_train, "n_test": n_test},
            "resources": vec,
            "raw_timing": {"training": train_meas, "inference": eval_meas, "training_repeats": train_rep,
                           "inference_repeats": eval_rep, "timing_trials": N_TIMING_TRIALS}}


def _dev_tune():
    tasks = [(s, make_prec_task(s)) for s in SEEDS_DEV]
    f1s, bces, pas = [], [], []
    for s, t in tasks:
        model = fit_rhem(t, s)
        z = predict_rhem(model, t["test"]["events"], t["test"]["query"])
        m = _metrics(z, t["test"]["Y"]); f1s.append(m["f1"]); bces.append(m["bce"]); pas.append(m["pattern_acc"])
    rhem_dev = {"channels": 4, "mean_dev_f1": float(np.mean(f1s)),
                "sd_dev_f1": float(np.std(f1s, ddof=1)), "mean_dev_bce": float(np.mean(bces)),
                "mean_dev_pattern_acc": float(np.mean(pas))}
    print("rhem dev", round(rhem_dev["mean_dev_f1"], 4), round(rhem_dev["mean_dev_bce"], 4), flush=True)
    dense_rows = []
    for kind, grid in (("dense_mlp64", MLP_GRID), ("dense_mlp64_cb", MLP_GRID), ("dense_gru", GRU_GRID)):
        for cfg in grid:
            f1s, bces = [], []
            for s, t in tasks:
                model, steps, params = _dense_fit(kind, t, cfg["hidden"], cfg["lr"], cfg["epochs"], s)
                z = _dense_logits(model, kind, t)
                m = _metrics(z, t["test"]["Y"]); f1s.append(m["f1"]); bces.append(m["bce"])
            row = {**cfg, "mean_dev_f1": float(np.mean(f1s)), "sd_dev_f1": float(np.std(f1s, ddof=1)),
                   "mean_dev_bce": float(np.mean(bces))}
            dense_rows.append({"family": kind, **row})
            print(kind, "dev", cfg, round(row["mean_dev_f1"], 4), round(row["mean_dev_bce"], 4), flush=True)
    selected = {"rhem": {"channels": 4}}
    for fam in ("dense_mlp64", "dense_mlp64_cb", "dense_gru"):
        rows = [r for r in dense_rows if r["family"] == fam]
        b = max(rows, key=lambda r: (r["mean_dev_f1"], -r["mean_dev_bce"]))
        selected[fam] = {"hidden": b["hidden"], "lr": b["lr"], "epochs": b["epochs"]}
    return {"rhem_dev": rhem_dev, "dense_grid": dense_rows, "selected": selected}


def _summarize(records, models):
    out = {}
    for m in models:
        recs = [r for r in records if r["model"] == m]
        cap = {k: _mean_sd([r["capability"][k] for r in recs]) for k in ("f1", "pattern_acc", "bce")}
        res = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            res[axis] = _mean_sd([float(v) for v in vals]) if all(v is not None for v in vals) else None
        out[m] = {"n_seeds": len(recs), "capability": cap, "resources": res}
    return out


def _paired_ratios(records, cand, base):
    key = {(r["model"], r["seed"]): r for r in records}
    out = {}
    for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
        ratios = []
        for s in SEEDS_HELD:
            c = key[(cand, s)]["resources"].get(axis); b = key[(base, s)]["resources"].get(axis)
            if c is not None and b is not None and b > 0: ratios.append(float(c) / float(b))
            elif c is not None and b is not None and b == 0: ratios.append(1.0 if c == 0 else float("inf"))
        out[axis] = _mean_sd(ratios) if ratios else None
    return out


def _mean_vector(sm):
    return {a: (None if sm["resources"].get(a) is None else sm["resources"][a]["mean"]) for a in RESOURCE_AXES}


def _verdict(summary, records, best_base, primary):
    cap_ok = summary["rhem"]["capability"]["f1"]["mean"] >= summary[best_base]["capability"]["f1"]["mean"] - CAPABILITY_TOL
    pr = _paired_ratios(records, "rhem", primary)
    gate = evaluate_resource_gate(_mean_vector(summary[primary]), _mean_vector(summary["rhem"]), capability_ok=cap_ok,
        capability_notes={"primary_metric": "f1", "tolerance_abs": CAPABILITY_TOL, "best_baseline": best_base,
                          "primary_comparator": primary})
    physical = ["training_wall_seconds", "training_cpu_seconds", "training_peak_rss_bytes",
                "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample"]
    timing = {"training_wall_seconds", "training_cpu_seconds", "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample"}
    rv = {a: (None if pr[a] is None else pr[a]["mean"]) for a in RESOURCE_AXES + DIAGNOSTIC_FIELDS}
    phys = {a: rv[a] for a in physical if rv[a] is not None}
    big = any(v <= 1.0 / 1.5 for v in phys.values())
    worse = [{"axis": a, "ratio": rv[a], "limit": 1.10 if a in timing else 1.0}
             for a in RESOURCE_AXES if rv[a] is not None and rv[a] > (1.10 if a in timing else 1.0) + 1e-12]
    survives = bool(cap_ok and big and not worse)
    status = ("killed_capability_parity_failed" if not cap_ok else
              ("survives_stage1_screen_energy_unmeasured" if survives else "killed_stage1_resource_rule"))
    return {"capability_ok": bool(cap_ok), "best_baseline_by_heldout": best_base, "primary_comparator": primary,
            "primary_ratios": rv, "physical_axes": phys, "has_1.5x_physical_reduction": bool(big),
            "axes_worse_than_limit": worse, "survives_stage1_rule": survives, "status": status,
            "gate_report": gate, "note": "Stage 1 screen only; energy unmeasured blocks full gate pass; survivor is a narrow synthetic-task signal requiring Stage 2 scaling and varied-task checks."}


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        print(MARKER + json.dumps(_child(sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4]))))
        return
    dev = _dev_tune(); sel = dev["selected"]; print("selected:", json.dumps(sel), flush=True)
    script = str(Path(__file__).resolve()); records = []
    for m in MODELS:
        for s in SEEDS_HELD:
            proc = subprocess.run([sys.executable, script, "--child", m, str(s), json.dumps(sel[m])],
                                  capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                print(proc.stdout); print(proc.stderr, file=sys.stderr); raise SystemExit(f"child failed {m} {s}")
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
            if not lines: print(proc.stdout); raise SystemExit(f"no marker {m} {s}")
            rec = json.loads(lines[-1][len(MARKER):]); records.append(rec); rv = rec["resources"]
            print(f"{m:15s} seed {s}: F1={rec['capability']['f1']:.4f} PA={rec['capability']['pattern_acc']:.4f} "
                  f"train_wall={rv['training_wall_seconds']:.4f}s infer_us={rv['inference_wall_seconds_per_sample']*1e6:.2f} "
                  f"rss={rv['training_peak_rss_bytes']}", flush=True)
    summary = _summarize(records, MODELS)
    best_base = max(MODELS[1:], key=lambda m: summary[m]["capability"]["f1"]["mean"])
    bf1 = summary[best_base]["capability"]["f1"]["mean"]
    tied = [m for m in MODELS[1:] if bf1 - summary[m]["capability"]["f1"]["mean"] <= CAPABILITY_TOL]
    primary = min(tied, key=lambda m: summary[m]["resources"]["model_bytes"]["mean"])
    verdict = _verdict(summary, records, best_base, primary)
    payload = {"experiment": "H08_RHEM_stage1_screen", "protocol": "docs/STAGE1_PROTOCOL_H08.md",
        "config": {"task": "PREC-1 delayed sparse event recall", "seeds_dev": SEEDS_DEV, "seeds_held": SEEDS_HELD,
                   "dev_selection": dev, "rhem_channels": 4, "dense_threads": DENSE_THREADS, "dense_batch": DENSE_BATCH,
                   "timing_trials": N_TIMING_TRIALS, "capability_tolerance_abs": CAPABILITY_TOL,
                   "measurement": "isolated child per model x held-out seed; unmeasured warm-up then median of 3 trials; RSS sampled every 5 ms; energy not instrumented; shared host; cb baseline codebook projection inside timed inference."},
        "environment": environment_info(), "records": records, "summary": summary,
        "ratios": {f"rhem_vs_{m}": _paired_ratios(records, "rhem", m) for m in MODELS[1:]}, "verdict": verdict}
    out = ROOT / "results" / "h08_rhem_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out); print("verdict:", verdict["status"], "primary", primary)


if __name__ == "__main__":
    main()

