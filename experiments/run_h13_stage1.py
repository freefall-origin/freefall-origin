"""H13 GCPC Stage 1: dev tuning, held-out capability screen, resource screen.

Protocol: docs/STAGE1_PROTOCOL_H13.md (registered 2026-12-23, commit 3e35fe1).
Dev seeds 40-42; fresh held-out seeds 731-735.
Usage:
  python experiments/run_h13_stage1.py dev
  python experiments/run_h13_stage1.py heldout
Child mode:
  python experiments/run_h13_stage1.py --child MODEL SPLIT SEED CFG_JSON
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

from freefall_origin import gcpc
from freefall_origin import h13_baselines as hb
from freefall_origin import ruleworld as rw
from freefall_origin.resources import (
    DIAGNOSTIC_FIELDS,
    RESOURCE_AXES,
    build_resource_vector,
    environment_info,
    evaluate_resource_gate,
    measure_call,
)

SEEDS_DEV = [40, 41, 42]
SEEDS_HELD = [731, 732, 733, 734, 735]
CAPABILITY_TOL = 0.01
MEMORIZER_MARGIN = 0.10
RENAME_TOL = 0.05
N_TIMING_TRIALS = 3
MARKER = "RESULT_JSON:"

EXEC_SPLITS = list(rw.EXEC_SPLIT_NAMES)
GEN_SPLITS = ["gen_unseen", "gen_renamed"]
ALL_SPLITS = EXEC_SPLITS + GEN_SPLITS
NON_SEEN_SPLITS = list(rw.NON_SEEN_EXEC_SPLITS) + GEN_SPLITS

EXEC_FAMILIES = ["dense_mlp", "dense_gru", "tiny_transformer"]
GEN_FAMILIES = ["gen_mlp", "gen_gru", "gen_transformer"]
EXEC_MEMORIZERS = ["lookup_exact", "knn1"]
GEN_MEMORIZERS = ["gen_lookup", "gen_knn"]
EXEC_MODELS = ["gcpc"] + EXEC_MEMORIZERS + EXEC_FAMILIES
GEN_MODELS = ["gcpc"] + GEN_MEMORIZERS + GEN_FAMILIES

EXEC_GRID = {
    "dense_mlp": [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (64, 128) for lr in (0.003, 0.01) for ep in (20, 40)
    ],
    "dense_gru": [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (32, 64) for lr in (0.003, 0.01) for ep in (20, 40)
    ],
    "tiny_transformer": [
        {"d_model": d, "lr": lr, "epochs": ep}
        for d in (32, 64) for lr in (0.001, 0.003) for ep in (20, 40)
    ],
}
GEN_GRID = {
    "gen_mlp": [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (64, 128) for lr in (0.003, 0.01) for ep in (20, 40)
    ],
    "gen_gru": [
        {"hidden": h, "lr": lr, "epochs": ep}
        for h in (64, 128) for lr in (0.003, 0.01) for ep in (20, 40)
    ],
    "gen_transformer": [
        {"d_model": d, "lr": lr, "epochs": ep}
        for d in (32, 64) for lr in (0.001, 0.003) for ep in (20, 40)
    ],
}

TIMING_AXES = {
    "training_wall_seconds", "training_cpu_seconds",
    "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample",
}
MEM_MODEL_LOGICAL_AXES = {
    "training_peak_rss_bytes", "inference_peak_rss_bytes", "parameters", "model_bytes",
    "logical_forward_macs", "logical_update_writes", "training_examples", "training_data_bytes",
}
PHYSICAL_AXES = [
    "training_wall_seconds", "training_cpu_seconds", "training_peak_rss_bytes",
    "inference_wall_seconds_per_sample", "inference_cpu_seconds_per_sample",
]


def _mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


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


def _task_bundle(seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "exec_train": rw.make_exec_train(seed),
        "gen_train": rw.make_gen_train(seed),
        "gen_unseen": rw.make_gen_unseen(seed),
        "gen_renamed": rw.make_gen_renamed(seed),
    }
    for name in EXEC_SPLITS:
        out[name] = rw.make_exec_split(name, seed)
    return out


# ---------------------------------------------------------------------------
# Candidate evaluation helpers
# ---------------------------------------------------------------------------


def eval_candidate_bundle(tasks: dict[str, Any], shortest: dict) -> dict[str, Any]:
    units, unit_fit = gcpc.fit_units_from_task(tasks["exec_train"])
    exec_out = {}
    for split in EXEC_SPLITS:
        pred = gcpc.predict_exec(units, tasks[split])
        Y = tasks[split]["Y"]
        exec_out[split] = {
            "exact_acc": gcpc.exec_accuracy(pred, Y),
            "per_token_acc": float(np.mean(pred == Y)),
        }
    abl = gcpc.run_ablations(units, tasks["exec_train"], tasks["unseen_pairs"], tasks["triples"])
    gmodel, gcounts = gcpc.fit_gcpc_gen(tasks["gen_train"])
    gen_out = {}
    for split in GEN_SPLITS:
        progs = gcpc.predict_gcpc_gen(gmodel, tasks[split]["X"], tasks[split]["Y"])
        met = gcpc.eval_generation(progs, tasks[split]["X"], tasks[split]["Y"], shortest)
        met["reference_ce"] = None
        gen_out[split] = met
    return {
        "exec": exec_out,
        "gen": gen_out,
        "ablations": abl,
        "unit_fit": {
            "splits": [u["split"] for u in units],
            "vote_increments": unit_fit["vote_increments"],
            "stored_entries": unit_fit["stored_entries"],
        },
        "exec_counts": gcpc.exec_resource_counts(units, unit_fit, tasks["exec_train"]),
        "gen_counts": gcpc.gen_resource_counts(gcounts, tasks["gen_train"]),
    }


def _memorizer_dev(tasks: dict[str, Any], shortest: dict) -> dict[str, Any]:
    out = {"exec": {}, "gen": {}}
    for s in SEEDS_DEV:
        t = tasks[s]
        out["exec"][str(s)] = {}
        for name in EXEC_MEMORIZERS:
            if name == "lookup_exact":
                m = hb.ExecLookupExact().fit(t["exec_train"])
            else:
                m = hb.ExecKNN1().fit(t["exec_train"])
            out["exec"][str(s)][name] = {}
            for split in EXEC_SPLITS:
                pred = m.predict(t[split])
                Y = t[split]["Y"]
                out["exec"][str(s)][name][split] = {
                    "exact_acc": float(np.mean(np.all(pred == Y, axis=1))),
                    "per_token_acc": float(np.mean(pred == Y)),
                }
        out["gen"][str(s)] = {}
        for name in GEN_MEMORIZERS:
            if name == "gen_lookup":
                m = hb.GenLookup().fit(t["gen_train"])
            else:
                m = hb.GenKNN().fit(t["gen_train"])
            out["gen"][str(s)][name] = {}
            for split in GEN_SPLITS:
                progs = m.predict(t[split])
                out["gen"][str(s)][name][split] = gcpc.eval_generation(
                    progs, t[split]["X"], t[split]["Y"], shortest
                )
    return out


# ---------------------------------------------------------------------------
# Dev tuning
# ---------------------------------------------------------------------------


def _save_partial(partial: dict):
    path = ROOT / "results" / "h13_stage1_dev_partial.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(partial, indent=2), encoding="utf-8")


def dev_tune():
    tasks = {s: _task_bundle(s) for s in SEEDS_DEV}
    shortest = gcpc.oracle_shortest_programs()
    cand_records = []
    for s in SEEDS_DEV:
        rec = eval_candidate_bundle(tasks[s], shortest)
        cand_records.append({"seed": s, **rec})
    print("dev candidate evaluated", flush=True)
    memorizers = _memorizer_dev(tasks, shortest)
    print("dev memorizers evaluated", flush=True)

    partial_path = ROOT / "results" / "h13_stage1_dev_partial.json"
    partial = {}
    if partial_path.exists():
        try:
            partial = json.loads(partial_path.read_text(encoding="utf-8"))
        except Exception:
            partial = {}
    exec_res = partial.get("exec_results", {})
    gen_res = partial.get("gen_results", {})

    for family in EXEC_FAMILIES:
        if family in exec_res:
            continue
        fam_out = {}
        for ci, cfg in enumerate(EXEC_GRID[family]):
            per_seed = {}
            for s in SEEDS_DEV:
                model, info = hb.fit_exec_baseline(family, tasks[s]["exec_train"], cfg, s)
                per_seed[str(s)] = {}
                for split in EXEC_SPLITS:
                    logits = hb.predict_exec_logits(family, model, tasks[s][split])
                    per_seed[str(s)][split] = hb.exec_metrics_from_logits(
                        logits, tasks[s][split]["Y"]
                    )
            fam_out[str(ci)] = {"cfg": cfg, "per_seed": per_seed}
            accs = [per_seed[str(s)]["unseen_pairs"]["exact_acc"] for s in SEEDS_DEV]
            print(f"dev {family:16s} cfg{ci} {cfg} unseen_pairs_acc={np.mean(accs):.3f}", flush=True)
        exec_res[family] = fam_out
        partial["exec_results"] = exec_res
        _save_partial(partial)

    for family in GEN_FAMILIES:
        if family in gen_res:
            continue
        fam_out = {}
        for ci, cfg in enumerate(GEN_GRID[family]):
            per_seed = {}
            for s in SEEDS_DEV:
                model, info = hb.fit_gen_baseline(family, tasks[s]["gen_train"], cfg, s)
                per_seed[str(s)] = {}
                for split in GEN_SPLITS:
                    progs = hb.predict_gen_programs(family, model, tasks[s][split])
                    met = gcpc.eval_generation(progs, tasks[s][split]["X"], tasks[s][split]["Y"], shortest)
                    met["reference_ce"] = hb.gen_reference_ce(family, model, tasks[s][split], shortest)
                    per_seed[str(s)][split] = met
            fam_out[str(ci)] = {"cfg": cfg, "per_seed": per_seed}
            vals = [per_seed[str(s)]["gen_unseen"]["validity_rate"] for s in SEEDS_DEV]
            print(f"dev {family:16s} cfg{ci} {cfg} gen_unseen_validity={np.mean(vals):.3f}", flush=True)
        gen_res[family] = fam_out
        partial["gen_results"] = gen_res
        _save_partial(partial)

    # Build grid rows and freeze selections on dev seeds only.
    exec_rows = []
    for family in EXEC_FAMILIES:
        for ci, cfg in enumerate(EXEC_GRID[family]):
            entry = exec_res[family][str(ci)]
            for split in EXEC_SPLITS:
                accs = [entry["per_seed"][str(s)][split]["exact_acc"] for s in SEEDS_DEV]
                ces = [entry["per_seed"][str(s)][split]["ce"] for s in SEEDS_DEV]
                pts = [entry["per_seed"][str(s)][split]["per_token_acc"] for s in SEEDS_DEV]
                exec_rows.append({
                    "family": family, "config_index": ci, "config": cfg, "split": split,
                    "mean_exact_acc": float(np.mean(accs)), "sd_exact_acc": float(np.std(accs, ddof=1)),
                    "mean_per_token_acc": float(np.mean(pts)),
                    "mean_ce": float(np.mean(ces)), "sd_ce": float(np.std(ces, ddof=1)),
                })
    gen_rows = []
    for family in GEN_FAMILIES:
        for ci, cfg in enumerate(GEN_GRID[family]):
            entry = gen_res[family][str(ci)]
            for split in GEN_SPLITS:
                val = [entry["per_seed"][str(s)][split]["validity_rate"] for s in SEEDS_DEV]
                nov = [entry["per_seed"][str(s)][split]["novelty_rate"] for s in SEEDS_DEV]
                rce = [entry["per_seed"][str(s)][split]["reference_ce"] for s in SEEDS_DEV]
                gen_rows.append({
                    "family": family, "config_index": ci, "config": cfg, "split": split,
                    "mean_validity_rate": float(np.mean(val)), "sd_validity_rate": float(np.std(val, ddof=1)),
                    "mean_novelty_rate": float(np.mean(nov)),
                    "mean_reference_ce": float(np.mean(rce)), "sd_reference_ce": float(np.std(rce, ddof=1)),
                })

    exec_selections: dict[str, dict[str, Any]] = {}
    for split in EXEC_SPLITS:
        exec_selections[split] = {}
        for family in EXEC_FAMILIES:
            rows = [r for r in exec_rows if r["split"] == split and r["family"] == family]
            best = max(rows, key=lambda r: (r["mean_exact_acc"], -r["mean_ce"]))
            exec_selections[split][family] = best["config"]
    gen_selections: dict[str, dict[str, Any]] = {}
    for split in GEN_SPLITS:
        gen_selections[split] = {}
        for family in GEN_FAMILIES:
            rows = [r for r in gen_rows if r["split"] == split and r["family"] == family]
            best = max(rows, key=lambda r: (r["mean_validity_rate"], -r["mean_reference_ce"]))
            gen_selections[split][family] = best["config"]

    payload = {
        "experiment": "H13_GCPC_stage1_dev_tuning",
        "protocol": "docs/STAGE1_PROTOCOL_H13.md",
        "protocol_commit": _git_head("docs/STAGE1_PROTOCOL_H13.md"),
        "implementation_commit": _git_head(),
        "seeds_dev": SEEDS_DEV,
        "dev_selection_rule": "highest mean dev primary metric; tie-break lower mean dev CE (EXEC: CE on dev Y; GEN: teacher-forced CE of oracle-shortest reference program)",
        "candidate_dev_records": cand_records,
        "memorizer_dev": memorizers,
        "exec_grid_rows": exec_rows,
        "gen_grid_rows": gen_rows,
        "exec_selections": exec_selections,
        "gen_selections": gen_selections,
        "environment": environment_info(),
    }
    out = ROOT / "results" / "h13_stage1_dev.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)
    print("exec selections:", json.dumps(exec_selections), flush=True)
    print("gen selections:", json.dumps(gen_selections), flush=True)


# ---------------------------------------------------------------------------
# Held-out Stage 1A
# ---------------------------------------------------------------------------


def _summarize_exec(records: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for split in EXEC_SPLITS:
        out[split] = {}
        for model in EXEC_MODELS:
            recs = [r for r in records if r["split"] == split and r["model"] == model]
            if not recs:
                continue
            accs = [r["metrics"]["exact_acc"] for r in recs]
            pts = [r["metrics"]["per_token_acc"] for r in recs]
            ces = [r["metrics"]["ce"] for r in recs if r["metrics"].get("ce") is not None]
            out[split][model] = {
                "n_seeds": len(recs), "exact_acc": _mean_sd(accs),
                "per_token_acc": _mean_sd(pts),
                "ce": _mean_sd(ces) if ces else None,
                "model_bytes": _mean_sd([r["model_bytes"] for r in recs if "model_bytes" in r]) if any("model_bytes" in r for r in recs) else None,
            }
    return out


def _summarize_gen(records: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    keys = ["validity_rate", "novelty_rate", "mean_generated_length", "exact_shortest_rate", "reference_ce"]
    for split in GEN_SPLITS:
        out[split] = {}
        for model in GEN_MODELS:
            recs = [r for r in records if r["split"] == split and r["model"] == model]
            if not recs:
                continue
            entry: dict[str, Any] = {"n_seeds": len(recs)}
            for k in keys:
                vals = [r["metrics"].get(k) for r in recs if r["metrics"].get(k) is not None]
                entry[k] = _mean_sd(vals) if vals else None
            if any("model_bytes" in r for r in recs):
                entry["model_bytes"] = _mean_sd([r["model_bytes"] for r in recs if "model_bytes" in r])
            else:
                entry["model_bytes"] = None
            out[split][model] = entry
    return out


def _choose_comparator(sm: dict[str, Any], dense_fams: list[str], primary_key: str):
    means = {m: sm[m][primary_key]["mean"] for m in dense_fams}
    best_fam = max(means, key=lambda m: means[m])
    best = means[best_fam]
    tied = [m for m in dense_fams if best - means[m] <= CAPABILITY_TOL + 1e-12]
    mb = {m: (sm[m]["model_bytes"]["mean"] if sm[m].get("model_bytes") else float("inf")) for m in dense_fams}
    primary = min(tied, key=lambda m: (mb[m], -means[m]))
    return {
        "best_dense_family": best_fam, "best_dense_mean": float(best),
        "dense_means": {m: float(v) for m, v in means.items()},
        "tied_families": tied, "primary_comparator": primary,
        "primary_model_bytes": float(mb[primary]),
    }


def _aggregate_ablations(ablation_records: list[dict[str, Any]]) -> dict[str, Any]:
    per_op_drops = []
    for op in range(rw.NUM_OPS):
        vals = [r["unit_deletion"]["per_op"][op]["drop"] for r in ablation_records]
        per_op_drops.append(_mean_sd(vals))
    op_means = [d["mean"] for d in per_op_drops]
    unit_mean = float(np.mean(op_means))
    n_ge = int(sum(v >= 0.10 - 1e-12 for v in op_means))
    no_growth = _mean_sd([r["no_growth"]["drop"] for r in ablation_records])
    comp_off = _mean_sd([r["composition_off"]["drop"] for r in ablation_records])
    unit_pass = bool(unit_mean >= 0.20 - 1e-12 and n_ge >= 5)
    ng_pass = bool(no_growth["mean"] >= 0.10 - 1e-12)
    co_pass = bool(comp_off["mean"] >= 0.30 - 1e-12)
    return {
        "per_op_unit_deletion_drop": {str(op): per_op_drops[op] for op in range(rw.NUM_OPS)},
        "unit_deletion_mean_drop": unit_mean,
        "unit_deletion_ops_ge_0.10": n_ge,
        "unit_deletion_gate": bool(unit_pass),
        "no_growth_drop": no_growth,
        "no_growth_gate": ng_pass,
        "composition_off_drop": comp_off,
        "composition_off_gate": co_pass,
        "all_gates_pass": bool(unit_pass and ng_pass and co_pass),
        "per_seed_records": ablation_records,
    }


def heldout_run():
    dev_path = ROOT / "results" / "h13_stage1_dev.json"
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    exec_sel = dev["exec_selections"]
    gen_sel = dev["gen_selections"]
    tasks = {s: _task_bundle(s) for s in SEEDS_HELD}
    shortest = gcpc.oracle_shortest_programs()

    # ---- Candidate (Exec + Gen + ablations) on held-out seeds ----
    cand_exec_records, cand_gen_records, ablation_records = [], [], []
    cand_meta = []
    for s in SEEDS_HELD:
        t = tasks[s]
        t0 = t
        bundle = eval_candidate_bundle(t0, shortest)
        for split in EXEC_SPLITS:
            met = bundle["exec"][split]
            cand_exec_records.append({
                "model": "gcpc", "seed": s, "split": split,
                "metrics": {"exact_acc": met["exact_acc"], "per_token_acc": met["per_token_acc"], "ce": None},
                "model_bytes": bundle["exec_counts"]["model_bytes"],
            })
        for split in GEN_SPLITS:
            met = bundle["gen"][split]
            cand_gen_records.append({
                "model": "gcpc", "seed": s, "split": split, "metrics": met,
                "model_bytes": bundle["gen_counts"]["model_bytes"],
            })
        ablation_records.append({"seed": s, **bundle["ablations"]})
        cand_meta.append({
            "seed": s, "unit_splits": bundle["unit_fit"]["splits"],
            "unit_vote_increments": bundle["unit_fit"]["vote_increments"],
            "unit_stored_entries": bundle["unit_fit"]["stored_entries"],
            "exec_counts": bundle["exec_counts"], "gen_counts": bundle["gen_counts"],
        })
        print(f"heldout candidate seed {s} done", flush=True)

    # ---- Memorizers ----
    exec_records = list(cand_exec_records)
    gen_records = list(cand_gen_records)
    for s in SEEDS_HELD:
        t = tasks[s]
        for name in EXEC_MEMORIZERS:
            m = hb.ExecLookupExact().fit(t["exec_train"]) if name == "lookup_exact" else hb.ExecKNN1().fit(t["exec_train"])
            for split in EXEC_SPLITS:
                pred = m.predict(t[split])
                Y = t[split]["Y"]
                exec_records.append({
                    "model": name, "seed": s, "split": split,
                    "metrics": {"exact_acc": float(np.mean(np.all(pred == Y, axis=1))),
                                "per_token_acc": float(np.mean(pred == Y)), "ce": None},
                })
        for name in GEN_MEMORIZERS:
            m = hb.GenLookup().fit(t["gen_train"]) if name == "gen_lookup" else hb.GenKNN().fit(t["gen_train"])
            for split in GEN_SPLITS:
                progs = m.predict(t[split])
                met = gcpc.eval_generation(progs, t[split]["X"], t[split]["Y"], shortest)
                met["reference_ce"] = None
                gen_records.append({"model": name, "seed": s, "split": split, "metrics": met})
    print("heldout memorizers done", flush=True)

    # ---- Neural baselines: refit each dev-selected config once per held-out seed ----
    for family in EXEC_FAMILIES:
        unique = {}
        for split in EXEC_SPLITS:
            cfg = exec_sel[split][family]
            key = json.dumps(cfg, sort_keys=True)
            unique.setdefault(key, {"cfg": cfg, "splits": []})["splits"].append(split)
        for s in SEEDS_HELD:
            for u in unique.values():
                model, info = hb.fit_exec_baseline(family, tasks[s]["exec_train"], u["cfg"], s)
                for split in u["splits"]:
                    logits = hb.predict_exec_logits(family, model, tasks[s][split])
                    met = hb.exec_metrics_from_logits(logits, tasks[s][split]["Y"])
                    exec_records.append({
                        "model": family, "seed": s, "split": split, "config": u["cfg"],
                        "metrics": met, "params": info["params"], "steps": info["steps"],
                        "model_bytes": info["params"] * 4,
                    })
        print(f"heldout {family} done", flush=True)
    for family in GEN_FAMILIES:
        unique = {}
        for split in GEN_SPLITS:
            cfg = gen_sel[split][family]
            key = json.dumps(cfg, sort_keys=True)
            unique.setdefault(key, {"cfg": cfg, "splits": []})["splits"].append(split)
        for s in SEEDS_HELD:
            for u in unique.values():
                model, info = hb.fit_gen_baseline(family, tasks[s]["gen_train"], u["cfg"], s)
                for split in u["splits"]:
                    t = tasks[s][split]
                    progs = hb.predict_gen_programs(family, model, t)
                    met = gcpc.eval_generation(progs, t["X"], t["Y"], shortest)
                    met["reference_ce"] = hb.gen_reference_ce(family, model, t, shortest)
                    gen_records.append({
                        "model": family, "seed": s, "split": split, "config": u["cfg"],
                        "metrics": met, "params": info["params"], "steps": info["steps"],
                        "model_bytes": info["params"] * 4,
                    })
        print(f"heldout {family} done", flush=True)

    exec_summary = _summarize_exec(exec_records)
    gen_summary = _summarize_gen(gen_records)
    summaries = {"exec": exec_summary, "gen": gen_summary}

    # ---- Stage 1A gates ----
    failed = []
    comp_by_split = {}
    for split in ALL_SPLITS:
        if split in EXEC_SPLITS:
            comp = _choose_comparator(exec_summary[split], EXEC_FAMILIES, "exact_acc")
            cand_val = exec_summary[split]["gcpc"]["exact_acc"]["mean"]
        else:
            comp = _choose_comparator(gen_summary[split], GEN_FAMILIES, "validity_rate")
            cand_val = gen_summary[split]["gcpc"]["validity_rate"]["mean"]
        comp["candidate_mean"] = float(cand_val)
        comp["parity_ok"] = bool(cand_val >= comp["best_dense_mean"] - CAPABILITY_TOL - 1e-12)
        comp_by_split[split] = comp
        if not comp["parity_ok"]:
            failed.append(f"capability_parity:{split}")

    fid_prims = exec_summary["seen_primitives"]["gcpc"]["exact_acc"]["mean"]
    fid_pairs = exec_summary["seen_pairs"]["gcpc"]["exact_acc"]["mean"]
    fid_ok = bool(fid_prims >= 0.99 - 1e-12 and fid_pairs >= 0.99 - 1e-12)
    if not fid_ok:
        failed.append("in_distribution_fidelity")

    anti_mem = {}
    for split in NON_SEEN_SPLITS:
        is_exec = split in EXEC_SPLITS
        sm = exec_summary[split] if is_exec else gen_summary[split]
        pk = "exact_acc" if is_exec else "validity_rate"
        mems = EXEC_MEMORIZERS if is_exec else GEN_MEMORIZERS
        mem_means = {m: sm[m][pk]["mean"] for m in mems}
        best_mem_fam = max(mem_means, key=lambda m: mem_means[m])
        cand_val = sm["gcpc"][pk]["mean"]
        margin = cand_val - mem_means[best_mem_fam]
        ok = bool(margin >= MEMORIZER_MARGIN - 1e-12)
        anti_mem[split] = {
            "candidate": float(cand_val), "best_memorizer": best_mem_fam,
            "best_memorizer_mean": float(mem_means[best_mem_fam]),
            "margin": float(margin), "gate_margin_ge_0.10": ok,
            "memorizer_means": {m: float(v) for m, v in mem_means.items()},
        }
        if not ok:
            failed.append(f"anti_memorization:{split}")

    rename_ok = bool(
        exec_summary["renamed_unseen_pairs"]["gcpc"]["exact_acc"]["mean"]
        >= exec_summary["unseen_pairs"]["gcpc"]["exact_acc"]["mean"] - RENAME_TOL - 1e-12
    )
    if not rename_ok:
        failed.append("renaming_invariance")

    ablation_summary = _aggregate_ablations(ablation_records)
    if not ablation_summary["unit_deletion_gate"]:
        failed.append("ablation:unit_deletion")
    if not ablation_summary["no_growth_gate"]:
        failed.append("ablation:no_growth")
    if not ablation_summary["composition_off_gate"]:
        failed.append("ablation:composition_off")

    novelty = {}
    for split in GEN_SPLITS:
        sm = gen_summary[split]["gcpc"]
        val = sm["validity_rate"]["mean"]
        nov = sm["novelty_rate"]["mean"]
        ok = bool(nov >= 0.50 - 1e-12 and nov >= val - 0.01 - 1e-12)
        novelty[split] = {
            "validity_mean": float(val), "novelty_mean": float(nov),
            "novelty_ge_0.50": bool(nov >= 0.50 - 1e-12),
            "novelty_ge_validity_minus_0.01": bool(nov >= val - 0.01 - 1e-12),
            "gate_pass": ok,
        }
        if not ok:
            failed.append(f"generation_novelty:{split}")

    stage1a = {
        "passed": bool(not failed),
        "failed_criteria": failed,
        "in_distribution_fidelity": {
            "seen_primitives": float(fid_prims), "seen_pairs": float(fid_pairs),
            "gate": fid_ok, "threshold": 0.99,
        },
        "capability_parity": comp_by_split,
        "anti_memorization": anti_mem,
        "renaming_invariance": {
            "unseen_pairs": exec_summary["unseen_pairs"]["gcpc"]["exact_acc"]["mean"],
            "renamed_unseen_pairs": exec_summary["renamed_unseen_pairs"]["gcpc"]["exact_acc"]["mean"],
            "tolerance": RENAME_TOL, "gate": rename_ok,
        },
        "ablations": ablation_summary,
        "generation_novelty": novelty,
        "candidate_meta": cand_meta,
    }

    payload: dict[str, Any] = {
        "experiment": "H13_GCPC_stage1_heldout",
        "protocol": "docs/STAGE1_PROTOCOL_H13.md",
        "protocol_commit": _git_head("docs/STAGE1_PROTOCOL_H13.md"),
        "implementation_commit": _git_head(),
        "seeds_dev": SEEDS_DEV, "seeds_held": SEEDS_HELD,
        "dev_selections": {"exec": exec_sel, "gen": gen_sel},
        "dev_results_file": "results/h13_stage1_dev.json",
        "environment": environment_info(),
        "exec_records": exec_records,
        "gen_records": gen_records,
        "summary": summaries,
        "stage1a": stage1a,
    }

    if failed:
        payload["verdict"] = {
            "status": "killed_stage1_capability_failed",
            "failed_criteria": failed,
            "note": "H13 killed at the pre-registered Stage 1A capability/anti-memorization screen; no Stage 1B resource run.",
        }
        out = ROOT / "results" / "h13_stage1_results.json"
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("wrote", out)
        print("verdict: killed_stage1_capability_failed", failed)
        return

    # ---- Stage 1B resource screen (isolated children, only after 1A passes) ----
    print("Stage 1A passed; starting Stage 1B isolated resource screen", flush=True)
    script = str(Path(__file__).resolve())
    resource_records = []
    for split in ALL_SPLITS:
        comp_family = comp_by_split[split]["primary_comparator"]
        if split in EXEC_SPLITS:
            comp_cfg = exec_sel[split][comp_family]
        else:
            comp_cfg = gen_sel[split][comp_family]
        for s in SEEDS_HELD:
            for model_name, cfg in (("gcpc", {}), (comp_family, comp_cfg)):
                proc = subprocess.run(
                    [sys.executable, script, "--child", model_name, split, str(s), json.dumps(cfg)],
                    capture_output=True, text=True, timeout=1800,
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
                pk = "exact_acc" if split in EXEC_SPLITS else "validity_rate"
                print(
                    f"stage1b {split:22s} {model_name:16s} seed {s}: {pk}={cap[pk]:.4f} "
                    f"train={rv['training_wall_seconds']:.4f}s infer_us={rv['inference_wall_seconds_per_sample']*1e6:.2f} "
                    f"bytes={rv['model_bytes']}", flush=True,
                )

    # Summaries of resource vectors.
    def _summ_resources(recs):
        out = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            vals = [r["resources"].get(axis) for r in recs]
            if all(v is not None for v in vals) and vals:
                out[axis] = _mean_sd([float(v) for v in vals])
            else:
                out[axis] = None
        return out

    res_summary = {}
    for split in ALL_SPLITS:
        res_summary[split] = {}
        for model_name in ("gcpc", comp_by_split[split]["primary_comparator"]):
            recs = [r for r in resource_records if r["split"] == split and r["model"] == model_name]
            res_summary[split][model_name] = {
                "n_seeds": len(recs),
                "capability": {
                    k: _mean_sd([r["capability"][k] for r in recs if r["capability"].get(k) is not None])
                    for k in ("exact_acc", "validity_rate", "novelty_rate")
                    if any(r["capability"].get(k) is not None for r in recs)
                },
                "resources": _summ_resources(recs),
            }

    def _ratio(c, b):
        if c is None or b is None:
            return None
        c, b = float(c), float(b)
        if b > 0:
            return c / b
        if b == 0 and c == 0:
            return 1.0
        return None  # comparator zero, candidate positive -> worse/unmeasured

    split_verdicts = {}
    for split in ALL_SPLITS:
        comp_family = comp_by_split[split]["primary_comparator"]
        cs = res_summary[split]["gcpc"]["resources"]
        bs = res_summary[split][comp_family]["resources"]
        ratios_mean = {}
        ratios_paired = {}
        for axis in RESOURCE_AXES + DIAGNOSTIC_FIELDS:
            cm = cs[axis]["mean"] if cs[axis] else None
            bm = bs[axis]["mean"] if bs[axis] else None
            ratios_mean[axis] = _ratio(cm, bm)
            # paired per-seed ratios (diagnostic)
            paired = []
            for s in SEEDS_HELD:
                crec = next((r for r in resource_records if r["split"] == split and r["model"] == "gcpc" and r["seed"] == s), None)
                brec = next((r for r in resource_records if r["split"] == split and r["model"] == comp_family and r["seed"] == s), None)
                if crec is None or brec is None:
                    continue
                cv, bv = crec["resources"].get(axis), brec["resources"].get(axis)
                if cv is not None and bv is not None:
                    rr = _ratio(cv, bv)
                    if rr is not None:
                        paired.append(rr)
            ratios_paired[axis] = _mean_sd(paired) if paired else None
        worse = []
        for axis in sorted(TIMING_AXES):
            r = ratios_mean.get(axis)
            if r is None or r > 1.10 + 1e-12:
                worse.append({"axis": axis, "ratio": r, "limit": 1.10})
        for axis in sorted(MEM_MODEL_LOGICAL_AXES):
            r = ratios_mean.get(axis)
            if r is None or r > 1.00 + 1e-12:
                worse.append({"axis": axis, "ratio": r, "limit": 1.00})
        physical = {a: ratios_mean.get(a) for a in PHYSICAL_AXES if ratios_mean.get(a) is not None}
        big = any(v <= (1.0 / 1.5) + 1e-12 for v in physical.values())
        cap_ok = bool(comp_by_split[split]["parity_ok"])
        # Full 80% gate report on held-out mean vectors.
        base_vec = {axis: (bs[axis]["mean"] if bs[axis] else None) for axis in RESOURCE_AXES}
        cand_vec = {axis: (cs[axis]["mean"] if cs[axis] else None) for axis in RESOURCE_AXES}
        cand_vec["unmeasured_reasons"] = {
            "training_energy_joules": "energy not instrumented on this CPU-only platform",
            "inference_energy_joules": "energy not instrumented on this CPU-only platform",
        }
        gate = evaluate_resource_gate(
            base_vec, cand_vec, capability_ok=cap_ok, target_ratio=0.20,
            capability_notes={
                "primary_metric": "exact_acc" if split in EXEC_SPLITS else "validity_rate",
                "tolerance_abs": CAPABILITY_TOL, "best_dense_family": comp_by_split[split]["best_dense_family"],
                "primary_comparator": comp_family,
            },
        )
        survival = bool(cap_ok and not worse and big)
        split_verdicts[split] = {
            "primary_comparator": comp_family,
            "capability_ok": cap_ok,
            "ratios_of_heldout_means": ratios_mean,
            "paired_ratios_diagnostic": ratios_paired,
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
        "measurement": "isolated child per model x split x held-out seed; unmeasured warm-up then median of 3 timed trials; 5 ms RSS sampling; energy unmeasured",
    }
    payload["verdict"] = {
        "status": status,
        "stage1a_passed": True,
        "failed_resource_splits": failed_res,
        "strict_gate_overall": strict_overall,
        "note": ("Stage 1 synthetic capability + resource screen. Energy is unmeasured on this CPU-only laptop, so a full gate pass is impossible; "
                 "survival is not a frontier/80% claim and triggers only a separate Stage 2 protocol."),
    }
    out = ROOT / "results" / "h13_stage1_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)
    print("verdict:", status, "strict_gate:", strict_overall, "failed_resource:", failed_res)


# ---------------------------------------------------------------------------
# Isolated child measurement (Stage 1B)
# ---------------------------------------------------------------------------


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
    is_gen = split in GEN_SPLITS
    if is_gen:
        train_task = rw.make_gen_train(seed)
        test_task = rw.make_gen_unseen(seed) if split == "gen_unseen" else rw.make_gen_renamed(seed)
    else:
        train_task = rw.make_exec_train(seed)
        test_task = rw.make_exec_split(split, seed)
    n_test = len(test_task["X"])
    notes: dict[str, Any] = {"timing_trials": N_TIMING_TRIALS, "split": split, "seed": int(seed)}

    if model_name == "gcpc":
        if not is_gen:
            units0, fit0 = gcpc.fit_units_from_task(train_task)
            gcpc.predict_exec(units0, test_task)  # unmeasured warm-up
            train_reps, eval_reps = [], []
            last_pred, last_fit = None, None
            for _ in range(N_TIMING_TRIALS):
                (units, ufit), tm = measure_call(lambda: gcpc.fit_units_from_task(train_task))
                pred, em = measure_call(lambda: gcpc.predict_exec(units, test_task))
                train_reps.append(tm)
                eval_reps.append(em)
                last_pred, last_fit = pred, ufit
            Y = test_task["Y"]
            cap = {
                "exact_acc": float(np.mean(np.all(last_pred == Y, axis=1))),
                "per_token_acc": float(np.mean(last_pred == Y)),
            }
            logical_full = gcpc.exec_resource_counts(units0, last_fit, train_task)
            notes.update({
                "logical_forward_macs_note": "0 dense MACs; index routing/equality operations only",
                "logical_update_writes_note": "vote increments + stored routing/predicate entries",
                "unit_fit": {k: last_fit[k] for k in ("vote_increments", "stored_entries", "singles_used")},
                "model_bytes_note": "one uint8 per stored routing index / predicate index",
            })
        else:
            shortest = gcpc.oracle_shortest_programs()
            model0, counts0 = gcpc.fit_gcpc_gen(train_task)
            progs0 = gcpc.predict_gcpc_gen(model0, test_task["X"], test_task["Y"])
            gcpc.eval_generation(progs0, test_task["X"], test_task["Y"], shortest)
            train_reps, eval_reps = [], []
            last_progs, last_counts = None, None
            for _ in range(N_TIMING_TRIALS):
                (model, counts), tm = measure_call(lambda: gcpc.fit_gcpc_gen(train_task))
                progs, em = measure_call(lambda: gcpc.predict_gcpc_gen(model, test_task["X"], test_task["Y"]))
                train_reps.append(tm)
                eval_reps.append(em)
                last_progs, last_counts = progs, counts
            met = gcpc.eval_generation(last_progs, test_task["X"], test_task["Y"], shortest)
            cap = {"validity_rate": met["validity_rate"], "novelty_rate": met["novelty_rate"],
                   "mean_generated_length": met["mean_generated_length"],
                   "exact_shortest_rate": met["exact_shortest_rate"], "reference_ce": None}
            logical_full = gcpc.gen_resource_counts(counts0, train_task)
            notes.update({
                "logical_forward_macs_note": "0 dense MACs; index routing/equality lookup only",
                "logical_update_writes_note": "vote increments + stored unit entries + compiled program token/length writes",
                "programs_enumerated": counts0["programs_enumerated"],
                "library_size": counts0["library_size"],
                "compiled_library_entries": counts0["compiled_library_entries"],
                "compiled_token_writes": counts0["compiled_token_writes"],
                "model_bytes_note": "uint8 routing/predicate entries + compiled program token/length table",
            })
        logical = {k: logical_full[k] for k in (
            "logical_forward_macs", "logical_update_writes", "parameters", "model_bytes",
            "training_examples", "training_data_bytes",
        )}
    else:
        # Baseline comparator (dense neural)
        if not is_gen:
            model0, info0 = hb.fit_exec_baseline(model_name, train_task, cfg, seed)
            hb.predict_exec_logits(model_name, model0, test_task)
            train_reps, eval_reps = [], []
            last_logits, last_info = None, None
            for _ in range(N_TIMING_TRIALS):
                (model, info), tm = measure_call(
                    lambda: hb.fit_exec_baseline(model_name, train_task, cfg, seed)
                )
                logits, em = measure_call(lambda: hb.predict_exec_logits(model_name, model, test_task))
                train_reps.append(tm)
                eval_reps.append(em)
                last_logits, last_info = logits, info
            cap = hb.exec_metrics_from_logits(last_logits, test_task["Y"])
            logical_full = hb.exec_logical_counts(model_name, last_info, train_task, test_task)
            notes.update(logical_full["notes"])
            notes.update({"config": cfg, "params": last_info["params"], "optimizer_steps": last_info["steps"]})
        else:
            shortest = gcpc.oracle_shortest_programs()
            model0, info0 = hb.fit_gen_baseline(model_name, train_task, cfg, seed)
            hb.predict_gen_programs(model_name, model0, test_task)
            train_reps, eval_reps = [], []
            last_progs, last_info, last_model = None, None, None
            for _ in range(N_TIMING_TRIALS):
                (model, info), tm = measure_call(
                    lambda: hb.fit_gen_baseline(model_name, train_task, cfg, seed)
                )
                progs, em = measure_call(lambda: hb.predict_gen_programs(model_name, model, test_task))
                train_reps.append(tm)
                eval_reps.append(em)
                last_progs, last_info, last_model = progs, info, model
            met = gcpc.eval_generation(last_progs, test_task["X"], test_task["Y"], shortest)
            cap = {"validity_rate": met["validity_rate"], "novelty_rate": met["novelty_rate"],
                   "mean_generated_length": met["mean_generated_length"],
                   "exact_shortest_rate": met["exact_shortest_rate"],
                   "reference_ce": hb.gen_reference_ce(model_name, last_model, test_task, shortest)}
            logical_full = hb.gen_logical_counts(model_name, last_info, train_task, test_task)
            notes.update(logical_full["notes"])
            notes.update({"config": cfg, "params": last_info["params"], "optimizer_steps": last_info["steps"]})
        logical = {k: logical_full[k] for k in (
            "logical_forward_macs", "logical_update_writes", "parameters", "model_bytes",
            "training_examples", "training_data_bytes",
        )}

    train_meas, eval_meas = _median_measure(train_reps), _median_measure(eval_reps)
    vec = build_resource_vector(
        training_measured=train_meas, inference_measured=eval_meas, inference_samples=n_test,
        logical=logical, environment=environment_info(), notes=notes,
    )
    return {
        "model": model_name, "split": split, "seed": int(seed), "config": cfg,
        "task_shape": {"n_train": int(len(train_task["X"])), "n_test": int(n_test)},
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
