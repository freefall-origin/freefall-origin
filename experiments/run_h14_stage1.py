"""H14 LCC Stage 1: dev tuning, held-out capability screen, resource screen.

Protocol: docs/STAGE1_PROTOCOL_H14.md (registered 2026-12-23, commit a01d290;
amendment 1 reduced timed trials from 5 to 3 before any dev/held-out run).
Dev seeds 50-52; fresh held-out seeds 741-745.
Usage:
  python experiments/run_h14_stage1.py dev
  python experiments/run_h14_stage1.py heldout
Child mode:
  python experiments/run_h14_stage1.py --child MODEL SPLIT SEED CFG_JSON
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from freefall_origin import causalworld as cw
from freefall_origin import h14_baselines as hb
from freefall_origin import lcc
from freefall_origin.resources import (
    DIAGNOSTIC_FIELDS,
    RESOURCE_AXES,
    build_resource_vector,
    environment_info,
    evaluate_resource_gate,
    measure_call,
)

SEEDS_DEV = list(cw.SEEDS_DEV)
SEEDS_HELD = list(cw.SEEDS_HELD)
CAPABILITY_TOL = 0.01
MEMORIZER_MARGIN = 0.10
RENAME_TOL = 0.05
TV_TOL = 0.05
FIDELITY_MIN = 0.95
GEN_ACC_MIN = 0.95
GEN_VALID_MIN = 0.80
UNIT_MEAN_MIN = 0.20
UNIT_TYPE_MIN = 0.10
UNIT_TYPE_COUNT = 5
COMPOFF_MIN = 0.30
COND_TV_MIN = 0.05
COND_ACC_MIN = 0.10
N_TIMING_TRIALS = 3
MARKER = "RESULT_JSON:"

EXEC_SPLITS = list(cw.EXEC_SPLIT_NAMES)
GEN_SPLITS = list(cw.GEN_SPLIT_NAMES)
ALL_SPLITS = list(cw.ALL_SPLIT_NAMES)
NON_SEEN_EXEC = list(cw.NON_SEEN_EXEC_SPLITS)
DENSE_FAMILIES = list(hb.DENSE_FAMILIES)
MEMORIZERS = list(hb.MEMORIZERS)
MODELS = ["lcc"] + DENSE_FAMILIES + MEMORIZERS

TIMING_AXES = {
    "training_wall_seconds", "training_cpu_seconds",
    "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample",
}
MEM_MODEL_LOGICAL_AXES = {
    "training_peak_rss_bytes", "inference_peak_rss_bytes", "parameters", "model_bytes",
    "logical_forward_macs", "logical_update_writes",
}
PHYSICAL_AXES = [
    "training_wall_seconds", "training_cpu_seconds", "training_peak_rss_bytes",
    "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample",
]


def _grid() -> dict[str, list[dict[str, Any]]]:
    mlp = [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (32, 64) for lr in (0.001, 0.003) for ep in (100, 300)
    ]
    gru = [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (32, 64) for lr in (0.001, 0.003) for ep in (100, 300)
    ]
    tr = [
        {"d_model": d, "lr": lr, "epochs": ep}
        for d in (32, 64) for lr in (0.001, 0.003) for ep in (100, 300)
    ]
    return {"dense_mlp": mlp, "dense_gru": gru, "tiny_transformer": tr}


def _mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def _median(vals):
    v = [float(x) for x in vals if x is not None]
    return float(statistics.median(v)) if v else None


def _git_head(path: str | None = None) -> str | None:
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        if path is not None:
            cmd = ["git", "log", "-1", "--format=%H", "--", path]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
        s = out.stdout.strip()
        return s or None
    except Exception:
        return None


def _build_bundle(seed: int):
    train = cw.make_train(seed)
    splits = {name: cw.make_eval_split(name, seed, train_task=train) for name in ALL_SPLITS}
    return train, splits


def _metrics_for(pred: np.ndarray, task: dict[str, Any], split: str, seed: int) -> dict[str, Any]:
    m = lcc.dist_metrics(pred, task["targets"], TV_TOL)
    if split in GEN_SPLITS:
        m["validity_rate"] = lcc.validity_rate(pred, task["targets"], seed)
    return m


def _ablation_summary(ablation_records: list[dict[str, Any]]) -> dict[str, Any]:
    per_type = {}
    for t in cw.TYPE_NAMES:
        per_type[t] = float(np.mean([r["unit_deletion"]["per_type_drop"][t] for r in ablation_records]))
    unit_mean = float(np.mean(list(per_type.values())))
    n_ge = int(sum(v >= UNIT_TYPE_MIN - 1e-12 for v in per_type.values()))
    compoff = float(np.mean([r["composition_off"]["dist_acc_drop"] for r in ablation_records]))
    cond_tv = float(np.mean([r["conditioning"]["mean_tv_increase"] for r in ablation_records]))
    cond_acc = float(np.mean([r["conditioning"]["dist_acc_drop"] for r in ablation_records]))
    unit_ok = bool(unit_mean >= UNIT_MEAN_MIN - 1e-12 and n_ge >= UNIT_TYPE_COUNT)
    comp_ok = bool(compoff >= COMPOFF_MIN - 1e-12)
    cond_ok = bool(cond_tv >= COND_TV_MIN - 1e-12 and cond_acc >= COND_ACC_MIN - 1e-12)
    return {
        "unit_deletion": {
            "per_type_mean_drop": per_type, "mean_drop": unit_mean,
            "n_types_drop_ge_0.10": n_ge,
            "gate": {"mean_drop_min": UNIT_MEAN_MIN, "types_min": UNIT_TYPE_COUNT, "type_drop_min": UNIT_TYPE_MIN, "passed": unit_ok},
        },
        "composition_off": {
            "mean_dist_acc_drop": compoff,
            "gate": {"min": COMPOFF_MIN, "passed": comp_ok},
        },
        "conditioning": {
            "mean_tv_increase": cond_tv, "mean_dist_acc_drop": cond_acc,
            "gate": {"tv_increase_min": COND_TV_MIN, "dist_acc_drop_min": COND_ACC_MIN, "passed": cond_ok},
        },
        "all_passed": bool(unit_ok and comp_ok and cond_ok),
    }


def dev_tune():
    bundles = {s: _build_bundle(s) for s in SEEDS_DEV}
    cand_dev = {}
    ablation_records = []
    for s in SEEDS_DEV:
        train, splits = bundles[s]
        model, info = lcc.fit_lcc(train)
        cand_dev[str(s)] = {name: _metrics_for(lcc.predict_lcc(model, splits[name]), splits[name], name, s) for name in ALL_SPLITS}
        ablation_records.append({
            "seed": s,
            "unit_deletion": lcc.unit_deletion_ablation(model, splits["unseen_graphs"]),
            "composition_off": lcc.composition_off_ablation(model, splits["unseen_graphs"]),
            "conditioning": lcc.conditioning_ablation(model, splits["confounded"]),
        })
        print(f"dev candidate seed {s}: unseen_acc={cand_dev[str(s)]['unseen_graphs']['dist_acc']:.3f} "
              f"confounded_acc={cand_dev[str(s)]['confounded']['dist_acc']:.3f}", flush=True)

    grid = _grid()
    grid_rows: dict[str, list[dict[str, Any]]] = {}
    selections: dict[str, dict[str, Any]] = {}
    for kind in DENSE_FAMILIES:
        rows = []
        for cfg in grid[kind]:
            ex_acc, ex_tv, ug_acc, ug_tv, seen_acc = [], [], [], [], []
            last_info: dict[str, Any] | None = None
            for s in SEEDS_DEV:
                train, splits = bundles[s]
                model, info = hb.fit_baseline(kind, train, cfg, s)
                last_info = info
                for split in EXEC_SPLITS:
                    p = hb.predict_baseline(kind, model, splits[split])
                    met = lcc.dist_metrics(p, splits[split]["targets"], TV_TOL)
                    ex_acc.append(met["dist_acc"]); ex_tv.append(met["mean_tv"])
                    if split == "unseen_graphs":
                        ug_acc.append(met["dist_acc"]); ug_tv.append(met["mean_tv"])
                    elif split == "seen_graphs":
                        seen_acc.append(met["dist_acc"])
            row = {
                "config": cfg,
                "mean_exec_dist_acc": float(np.mean(ex_acc)),
                "mean_exec_tv": float(np.mean(ex_tv)),
                "mean_unseen_dist_acc": float(np.mean(ug_acc)),
                "mean_unseen_tv": float(np.mean(ug_tv)),
                "mean_seen_dist_acc": float(np.mean(seen_acc)),
                "params": int(last_info["params"]),
                "per_seed_unseen_dist_acc": ug_acc,
                "per_seed_unseen_tv": ug_tv,
            }
            rows.append(row)
            print(f"dev grid {kind:16s} {cfg}: exec_acc={row['mean_exec_dist_acc']:.4f} "
                  f"exec_tv={row['mean_exec_tv']:.4f} seen_acc={row['mean_seen_dist_acc']:.4f}", flush=True)
        best = max(
            rows,
            key=lambda r: (
                round(r["mean_exec_dist_acc"], 9),
                -r["mean_exec_tv"],
                -r["config"]["epochs"],
                -int(r["config"].get("hidden", r["config"].get("d_model", 0))),
            ),
        )
        selections[kind] = dict(best["config"])
        grid_rows[kind] = rows
        print("dev selected", kind, selections[kind], flush=True)

    payload = {
        "experiment": "H14_LCC_stage1_dev",
        "protocol": "docs/STAGE1_PROTOCOL_H14.md",
        "protocol_commit": _git_head("docs/STAGE1_PROTOCOL_H14.md"),
        "seeds_dev": SEEDS_DEV,
        "candidate_dev_sanity": cand_dev,
        "ablation_dev": _ablation_summary(ablation_records),
        "grid": grid_rows,
        "selections": selections,
        "note": "Dev-only tuning sanity (seeds 50-52); not a held-out capability result. Dense config selected by highest dev mean dist_acc over the 6 EXEC splits, tie-break lower dev mean TV, then fewer epochs/smaller width. Selections frozen before held-out 741-745.",
    }
    out = ROOT / "results" / "h14_stage1_dev.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


def heldout_run():
    dev_file = ROOT / "results" / "h14_stage1_dev.json"
    if not dev_file.exists():
        raise SystemExit("missing results/h14_stage1_dev.json; run dev stage first")
    dev_payload = json.loads(dev_file.read_text(encoding="utf-8"))
    selections = dev_payload["selections"]

    records: list[dict[str, Any]] = []
    ablation_records: list[dict[str, Any]] = []
    for seed in SEEDS_HELD:
        train, splits = _build_bundle(seed)
        cand_model, _ = lcc.fit_lcc(train)
        for split in ALL_SPLITS:
            pred = lcc.predict_lcc(cand_model, splits[split])
            records.append({"seed": int(seed), "split": split, "model": "lcc",
                            "metrics": _metrics_for(pred, splits[split], split, seed)})
        ablation_records.append({
            "seed": int(seed),
            "unit_deletion": lcc.unit_deletion_ablation(cand_model, splits["unseen_graphs"]),
            "composition_off": lcc.composition_off_ablation(cand_model, splits["unseen_graphs"]),
            "conditioning": lcc.conditioning_ablation(cand_model, splits["confounded"]),
        })
        for kind in DENSE_FAMILIES:
            cfg = selections[kind]
            model, info = hb.fit_baseline(kind, train, cfg, seed)
            for split in ALL_SPLITS:
                pred = hb.predict_baseline(kind, model, splits[split])
                records.append({
                    "seed": int(seed), "split": split, "model": kind,
                    "metrics": _metrics_for(pred, splits[split], split, seed),
                    "info": {"params": int(info["params"]), "steps": int(info["steps"]), "config": cfg},
                })
        for kind in MEMORIZERS:
            model, info = hb.fit_baseline(kind, train, {}, seed)
            for split in ALL_SPLITS:
                pred = hb.predict_baseline(kind, model, splits[split])
                records.append({
                    "seed": int(seed), "split": split, "model": kind,
                    "metrics": _metrics_for(pred, splits[split], split, seed),
                    "info": {"params": int(info["params"]), "steps": int(info["steps"]), "config": {}},
                })
        print(f"heldout capability seed {seed} done", flush=True)

    summary: dict[str, dict[str, Any]] = {}
    for split in ALL_SPLITS:
        summary[split] = {}
        for model in MODELS:
            recs = [r for r in records if r["split"] == split and r["model"] == model]
            entry: dict[str, Any] = {"n_seeds": len(recs)}
            for key in ("dist_acc", "mean_tv", "validity_rate"):
                vals = [r["metrics"][key] for r in recs if key in r["metrics"]]
                if vals:
                    entry[key] = _mean_sd(vals)
            params = [r["info"]["params"] for r in recs if "info" in r and "params" in r["info"]]
            if params:
                entry["params"] = {"mean": float(np.mean(params))}
            summary[split][model] = entry

    comp_by_split: dict[str, Any] = {}
    for split in ALL_SPLITS:
        accs = {f: summary[split][f]["dist_acc"]["mean"] for f in DENSE_FAMILIES}
        top = max(accs.values())
        tied = [f for f in DENSE_FAMILIES if accs[f] >= top - CAPABILITY_TOL - 1e-12]
        params = {}
        for f in DENSE_FAMILIES:
            recs = [r for r in records if r["split"] == split and r["model"] == f]
            params[f] = float(np.mean([r["info"]["params"] for r in recs]))
        primary = min(tied, key=lambda f: (params[f], DENSE_FAMILIES.index(f)))
        comp_by_split[split] = {
            "best_dense_family": max(DENSE_FAMILIES, key=lambda f: accs[f]),
            "top_dense_dist_acc": float(top),
            "tie_within_0.01": tied,
            "primary_comparator": primary,
            "dense_params": params,
        }

    def cand_acc(split: str) -> float:
        return float(summary[split]["lcc"]["dist_acc"]["mean"])

    failed: list[dict[str, Any]] = []
    fidelity_ok = bool(cand_acc("seen_graphs") >= FIDELITY_MIN - 1e-12)
    if not fidelity_ok:
        failed.append({"criterion": "fidelity_seen_graphs", "value": cand_acc("seen_graphs"), "min": FIDELITY_MIN})

    parity = {}
    for split in EXEC_SPLITS:
        ok = bool(cand_acc(split) >= comp_by_split[split]["top_dense_dist_acc"] - CAPABILITY_TOL - 1e-12)
        parity[split] = {
            "candidate": cand_acc(split),
            "best_dense": comp_by_split[split]["top_dense_dist_acc"],
            "gap": float(cand_acc(split) - comp_by_split[split]["top_dense_dist_acc"]),
            "tolerance": CAPABILITY_TOL, "passed": ok,
        }
        if not ok:
            failed.append({"criterion": f"capability_parity_{split}", **parity[split]})

    anti_mem = {}
    for split in NON_SEEN_EXEC:
        best_mem_model = max(MEMORIZERS, key=lambda m: summary[split][m]["dist_acc"]["mean"])
        best_mem = float(summary[split][best_mem_model]["dist_acc"]["mean"])
        margin = float(cand_acc(split) - best_mem)
        ok = bool(margin >= MEMORIZER_MARGIN - 1e-12)
        anti_mem[split] = {
            "candidate": cand_acc(split), "best_memorizer": best_mem_model,
            "best_memorizer_acc": best_mem, "margin": margin,
            "required_margin": MEMORIZER_MARGIN, "passed": ok,
        }
        if not ok:
            failed.append({"criterion": f"anti_memorization_{split}", **anti_mem[split]})

    rename_ok = bool(cand_acc("renamed_unseen") >= cand_acc("unseen_graphs") - RENAME_TOL - 1e-12)
    if not rename_ok:
        failed.append({"criterion": "renaming_invariance", "unseen": cand_acc("unseen_graphs"),
                       "renamed": cand_acc("renamed_unseen"), "tolerance": RENAME_TOL})

    abl = _ablation_summary(ablation_records)
    if not abl["all_passed"]:
        failed.append({"criterion": "causal_ablations", "ablation_summary": abl})

    gen = {}
    for split in GEN_SPLITS:
        acc = cand_acc(split)
        val = float(summary[split]["lcc"]["validity_rate"]["mean"])
        ok = bool(acc >= GEN_ACC_MIN - 1e-12 and val >= GEN_VALID_MIN - 1e-12)
        gen[split] = {"candidate_dist_acc": acc, "candidate_validity_rate": val,
                      "acc_min": GEN_ACC_MIN, "validity_min": GEN_VALID_MIN, "passed": ok}
        if not ok:
            failed.append({"criterion": f"generation_{split}", **gen[split]})

    stage1a = {
        "fidelity": {"seen_graphs": cand_acc("seen_graphs"), "min": FIDELITY_MIN, "passed": fidelity_ok},
        "capability_parity": parity,
        "anti_memorization": anti_mem,
        "renaming_invariance": {
            "unseen_graphs": cand_acc("unseen_graphs"),
            "renamed_unseen": cand_acc("renamed_unseen"),
            "tolerance": RENAME_TOL, "passed": rename_ok,
        },
        "ablations": abl,
        "generation": gen,
        "all_passed": bool(not failed),
    }

    payload: dict[str, Any] = {
        "experiment": "H14_LCC_stage1_heldout",
        "protocol": "docs/STAGE1_PROTOCOL_H14.md",
        "protocol_commit": _git_head("docs/STAGE1_PROTOCOL_H14.md"),
        "implementation_commit": _git_head(),
        "seeds_dev": SEEDS_DEV, "seeds_held": SEEDS_HELD,
        "dev_selections": selections,
        "dev_results_file": "results/h14_stage1_dev.json",
        "environment": environment_info(),
        "records": records,
        "summary": summary,
        "comparator_selection": comp_by_split,
        "stage1a": stage1a,
        "ablation_records": ablation_records,
        "stage1a_ablation_summary": abl,
    }

    if failed:
        payload["verdict"] = {
            "status": "killed_stage1_capability_failed",
            "failed_criteria": failed,
            "note": "H14 killed at the pre-registered Stage 1A capability/anti-memorization/ablation/generation screen; no Stage 1B resource run.",
        }
        out = ROOT / "results" / "h14_stage1_results.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("wrote", out)
        print("verdict: killed_stage1_capability_failed", [f.get("criterion") for f in failed])
        return

    # ---- Stage 1B resource screen ----
    print("Stage 1A passed; starting Stage 1B isolated resource screen", flush=True)
    script = str(Path(__file__).resolve())
    resource_records: list[dict[str, Any]] = []
    for split in ALL_SPLITS:
        comp_family = comp_by_split[split]["primary_comparator"]
        comp_cfg = selections[comp_family]
        for s in SEEDS_HELD:
            for model_name, cfg in (("lcc", {}), (comp_family, comp_cfg)):
                proc = subprocess.run(
                    [sys.executable, script, "--child", model_name, split, str(s), json.dumps(cfg)],
                    capture_output=True, text=True, timeout=3600,
                )
                if proc.returncode != 0:
                    print(proc.stdout)
                    print(proc.stderr, file=sys.stderr)
                    raise SystemExit(f"child failed {model_name} {split} {s}")
                lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARKER)]
                if not lines:
                    print(proc.stdout)
                    raise SystemExit(f"no marker {model_name} {split} {s}")
                rec = json.loads(lines[-1][len(MARKER):])
                rec["comparator_for_split"] = comp_family
                resource_records.append(rec)
                rv = rec["resources"]
                cap = rec["capability"]
                print(
                    f"stage1b {split:16s} {model_name:16s} seed {s}: dist_acc={cap['dist_acc']:.3f} "
                    f"train={rv['training_wall_seconds']:.4f}s "
                    f"infer_us={rv['inference_wall_seconds_per_sample']*1e6:.2f} "
                    f"bytes={rv['model_bytes']}", flush=True,
                )

    def _summ_resources(recs):
        out = {}
        robust = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            if all(v is not None for v in vals) and vals:
                out[axis] = _mean_sd([float(v) for v in vals])
                robust[axis] = _median([float(v) for v in vals]) if axis in TIMING_AXES else float(np.mean([float(v) for v in vals]))
            else:
                out[axis] = None
                robust[axis] = None
        return out, robust

    res_summary: dict[str, Any] = {}
    for split in ALL_SPLITS:
        res_summary[split] = {}
        for model_name in ("lcc", comp_by_split[split]["primary_comparator"]):
            recs = [r for r in resource_records if r["split"] == split and r["model"] == model_name]
            means, robust = _summ_resources(recs)
            caps = {}
            for k in ("dist_acc", "mean_tv", "validity_rate"):
                vals = [r["capability"][k] for r in recs if k in r["capability"] and r["capability"][k] is not None]
                if vals:
                    caps[k] = _mean_sd(vals)
            res_summary[split][model_name] = {
                "n_seeds": len(recs), "capability": caps,
                "resources": means, "robust_timing_medians": robust,
            }

    def _ratio(c, b):
        if c is None or b is None:
            return None
        c, b = float(c), float(b)
        if b > 0:
            return c / b
        if b == 0 and c == 0:
            return 1.0
        return None

    split_verdicts: dict[str, Any] = {}
    for split in ALL_SPLITS:
        comp_family = comp_by_split[split]["primary_comparator"]
        cs = res_summary[split]["lcc"]
        bs = res_summary[split][comp_family]
        ratios_mean = {}
        ratios_robust_timing = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            cm = cs["resources"][axis]["mean"] if cs["resources"][axis] else None
            bm = bs["resources"][axis]["mean"] if bs["resources"][axis] else None
            ratios_mean[axis] = _ratio(cm, bm)
            if axis in TIMING_AXES:
                ratios_robust_timing[axis] = _ratio(
                    cs["robust_timing_medians"][axis], bs["robust_timing_medians"][axis]
                )
        worse = []
        for axis in sorted(TIMING_AXES):
            r = ratios_robust_timing.get(axis)
            if r is None or r > 1.10 + 1e-12:
                worse.append({"axis": axis, "ratio": r, "limit": 1.10, "aggregation": "median_of_seed_trial_medians"})
        for axis in sorted(MEM_MODEL_LOGICAL_AXES):
            r = ratios_mean.get(axis)
            if r is None or r > 1.00 + 1e-12:
                worse.append({"axis": axis, "ratio": r, "limit": 1.00, "aggregation": "mean_of_seeds"})
        physical = {}
        for axis in PHYSICAL_AXES:
            physical[axis] = ratios_robust_timing.get(axis) if axis in TIMING_AXES else ratios_mean.get(axis)
        big = any(v is not None and v <= (1.0 / 1.5) + 1e-12 for v in physical.values())
        if split in GEN_SPLITS:
            cap_ok = bool(gen[split]["passed"])
        else:
            cap_ok = bool(parity[split]["passed"])
        base_vec = {axis: (bs["resources"][axis]["mean"] if bs["resources"][axis] else None) for axis in RESOURCE_AXES}
        cand_vec = {axis: (cs["resources"][axis]["mean"] if cs["resources"][axis] else None) for axis in RESOURCE_AXES}
        cand_vec["unmeasured_reasons"] = {
            "training_energy_joules": "energy not instrumented on this CPU-only platform",
            "inference_energy_joules": "energy not instrumented on this CPU-only platform",
        }
        gate = evaluate_resource_gate(
            base_vec, cand_vec, capability_ok=cap_ok, target_ratio=0.20,
            capability_notes={
                "primary_metric": "dist_acc",
                "tolerance_abs": CAPABILITY_TOL,
                "best_dense_family": comp_by_split[split]["best_dense_family"],
                "primary_comparator": comp_family,
            },
        )
        survival = bool(cap_ok and not worse and big)
        split_verdicts[split] = {
            "primary_comparator": comp_family,
            "capability_ok": cap_ok,
            "ratios_of_heldout_means": ratios_mean,
            "robust_timing_ratios": ratios_robust_timing,
            "physical_axes": physical,
            "has_1.5x_physical_reduction": bool(big),
            "axes_worse_than_limit": worse,
            "survives_stage1_resource_rule": survival,
            "gate_report": gate,
        }

    failed_res = [s for s, v in split_verdicts.items() if not v["survives_stage1_resource_rule"]]
    statuses = [split_verdicts[s]["gate_report"]["status"] for s in ALL_SPLITS]
    if any(st == "fail" for st in statuses):
        strict_overall = "fail"
    elif all(st == "pass" for st in statuses):
        strict_overall = "pass"
    else:
        strict_overall = "incomplete"
    status = "killed_stage1_resource_failed" if failed_res else "survives_stage1_screen_energy_unmeasured"

    payload["resource_records"] = resource_records
    payload["resource_summary"] = res_summary
    payload["stage1b"] = {
        "split_verdicts": split_verdicts,
        "failed_resource_splits": failed_res,
        "strict_gate_overall": strict_overall,
        "strict_gate_by_split": {s: split_verdicts[s]["gate_report"]["status"] for s in ALL_SPLITS},
        "measurement": "isolated child per model x split x held-out seed; 1 unmeasured warm-up + 3 timed trials (protocol amendment 1); per-seed timing = median of trials; survival timing = median across 5 seeds; non-timing = mean; 5 ms RSS sampling; energy unmeasured",
    }
    payload["verdict"] = {
        "status": status,
        "stage1a_passed": True,
        "failed_resource_splits": failed_res,
        "strict_gate_overall": strict_overall,
        "note": ("Stage 1 synthetic capability + resource screen. Energy is unmeasured on this CPU-only laptop, so a full gate pass is impossible; "
                 "survival is not a frontier/80% claim and triggers only a separate Stage 2 protocol."),
    }
    out = ROOT / "results" / "h14_stage1_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)
    print("verdict:", status, "strict_gate:", strict_overall, "failed_resource:", failed_res)


def _median_measure(ms):
    out = {}
    for key in (
        "wall_seconds", "cpu_seconds", "peak_sampled_rss_bytes", "rss_start_bytes",
        "rss_end_bytes", "rss_delta_bytes", "process_peak_working_set_bytes",
    ):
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


def _child(model_name: str, split: str, seed: int, cfg: dict[str, Any]) -> dict[str, Any]:
    train = cw.make_train(seed)
    test_task = cw.make_eval_split(split, seed, train_task=train)
    n_test = int(test_task["n_queries"])
    notes: dict[str, Any] = {"timing_trials": N_TIMING_TRIALS, "split": split, "seed": int(seed)}
    is_gen = split in GEN_SPLITS

    if model_name == "lcc":
        model0, info0 = lcc.fit_lcc(train)
        pred0 = lcc.predict_lcc(model0, test_task)
        lcc.dist_metrics(pred0, test_task["targets"], TV_TOL)  # warm-up
        train_reps, eval_reps = [], []
        last_model, last_info, last_pred = None, None, None
        for _ in range(N_TIMING_TRIALS):
            (model, info), tm = measure_call(lambda: lcc.fit_lcc(train))
            pred, em = measure_call(lambda: lcc.predict_lcc(model, test_task))
            train_reps.append(tm)
            eval_reps.append(em)
            last_model, last_info, last_pred = model, info, pred
        cap = lcc.dist_metrics(last_pred, test_task["targets"], TV_TOL)
        if is_gen:
            cap["validity_rate"] = lcc.validity_rate(last_pred, test_task["targets"], seed)
        logical_full = lcc.resource_counts(last_model)
        logical = {k: logical_full[k] for k in (
            "logical_forward_macs", "logical_update_writes", "parameters", "model_bytes",
            "training_examples", "training_data_bytes",
        )}
        notes.update(logical_full["notes"])
        notes.update({"used_cells": last_info["used_cells"]})
    elif model_name in DENSE_FAMILIES:
        model0, info0 = hb.fit_baseline(model_name, train, cfg, seed)
        pred0 = hb.predict_baseline(model_name, model0, test_task)
        lcc.dist_metrics(pred0, test_task["targets"], TV_TOL)  # warm-up
        train_reps, eval_reps = [], []
        last_model, last_info, last_pred = None, None, None
        for _ in range(N_TIMING_TRIALS):
            (model, info), tm = measure_call(lambda: hb.fit_baseline(model_name, train, cfg, seed))
            pred, em = measure_call(lambda: hb.predict_baseline(model_name, model, test_task))
            train_reps.append(tm)
            eval_reps.append(em)
            last_model, last_info, last_pred = model, info, pred
        cap = lcc.dist_metrics(last_pred, test_task["targets"], TV_TOL)
        if is_gen:
            cap["validity_rate"] = lcc.validity_rate(last_pred, test_task["targets"], seed)
        logical_full = hb.logical_counts(model_name, last_info, train, test_task)
        logical = {k: logical_full[k] for k in (
            "logical_forward_macs", "logical_update_writes", "parameters", "model_bytes",
            "training_examples", "training_data_bytes",
        )}
        notes.update(logical_full["notes"])
        notes.update({"config": cfg, "params": last_info["params"], "optimizer_steps": last_info["steps"]})
    else:
        raise SystemExit(f"unsupported child model {model_name}")

    train_meas, eval_meas = _median_measure(train_reps), _median_measure(eval_reps)
    vec = build_resource_vector(
        training_measured=train_meas, inference_measured=eval_meas, inference_samples=n_test,
        logical=logical, environment=environment_info(), notes=notes,
    )
    return {
        "model": model_name, "split": split, "seed": int(seed), "config": cfg,
        "task_shape": {"n_train_queries": int(len(train["queries"]["types"])), "n_test": n_test},
        "capability": cap,
        "resources": vec,
        "raw_timing": {"training": train_meas, "inference": eval_meas,
                       "training_repeats": train_reps, "inference_repeats": eval_reps,
                       "timing_trials": N_TIMING_TRIALS},
    }


def main():
    if len(sys.argv) >= 6 and sys.argv[1] == "--child":
        rec = _child(sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5]))
        print(MARKER + json.dumps(rec))
        return
    stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if stage == "dev":
        dev_tune()
    elif stage == "heldout":
        heldout_run()
    else:
        raise SystemExit(f"unknown stage {stage!r}")


if __name__ == "__main__":
    main()
