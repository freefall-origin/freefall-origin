"""Cycle 6 Stage 1 — FCLL depth-coverage diagnostic (registered protocol).

Protocol: docs/STAGE1_PROTOCOL_FCLL.md (registered before any held-out seed).
Dev seeds 60-62; fresh held-out seeds 761-765.

Usage:
  python experiments/run_fcll_stage1.py dev
  python experiments/run_fcll_stage1.py heldout <protocol_commit>
Child mode (spawned by the parent, one isolated process per arm x model x seed):
  python experiments/run_fcll_stage1.py --child ARM MODEL SEED OUT_JSON
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from freefall_origin import fcll
from freefall_origin import fcll_baselines as fb
from freefall_origin.resources import ResourceMonitor, environment_info

PROTOCOL_VERSION = "fcll-stage1-diagnostic-v1"
SEEDS_DEV = [60, 61, 62]
SEEDS_HELD = [761, 762, 763, 764, 765]
assert SEEDS_DEV == list(fcll.SEEDS_DEV)
assert SEEDS_HELD == list(fcll.SEEDS_HELD_RESERVED)

ARMS: dict[str, dict[str, Any]] = {
    "std": {"depths": (0, 1, 2), "n_examples": 480},
    "cover": {"depths": (0, 1, 2, 3, 4), "n_examples": 480},
}
MODEL_KINDS = ["tiny_transformer", "dense_mlp"]
MODEL_CFG: dict[str, dict[str, Any]] = {
    "tiny_transformer": {"d_model": 48, "nhead": 4, "ff": 96, "layers": 1},
    "dense_mlp": {"d_model": 48, "hidden": 96},
}
TRAIN_CFG: dict[str, Any] = {
    "epochs": 30, "batch_size": 32, "lr": 0.003, "weight_decay": 0.0,
    "max_len": 96, "threads": 1,
}
EVAL_SPECS: dict[str, dict[str, Any]] = {
    "seen": {"split": "seen_depth", "n_examples": 64, "depths": (0, 1, 2), "renamed": False},
    "near": {"split": "unseen_depth", "n_examples": 64, "depths": (3, 4), "renamed": False},
    "extrap": {"split": "extrap_depth", "n_examples": 64, "depths": (5,), "renamed": False},
    "renamed": {"split": "renamed_words", "n_examples": 64, "depths": (0, 1, 2), "renamed": True},
}
EVAL_NAMES = list(EVAL_SPECS)
CURVE_SPLIT = "seen"
UNIT_ABLATION_SPLIT = "seen"
UNIT_ABLATION_EXAMPLES = 32
TIMING_WARMUP = 1
TIMING_TRIALS = 3
FIRST_REACH_THRESHOLDS = (0.50, 0.80, 0.95)
DIAG_THRESHOLDS = {
    "near_gain_min": 0.20,
    "near_mastery": 0.80,
    "extrap_mastery": 0.50,
}
ENERGY_NOTE = "energy not instrumented; recorded null"


def _build_data(seed: int, arm: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    spec = ARMS[arm]
    train = fcll.make_command_data(
        seed, "train", n_examples=int(spec["n_examples"]), depths=tuple(spec["depths"]))
    evals = {
        name: fcll.make_command_data(
            seed, s["split"], n_examples=int(s["n_examples"]),
            depths=tuple(s["depths"]), renamed=bool(s["renamed"]))
        for name, s in EVAL_SPECS.items()
    }
    return train, evals


def _first_reach(history: list[dict[str, Any]], split: str,
                 threshold: float) -> dict[str, int] | None:
    for rec in history:
        if int(rec["epoch"]) < 1:
            continue
        if rec["eval"][split]["exact_acc"] >= threshold:
            return {"step": int(rec["step"]), "epoch": int(rec["epoch"])}
    return None


def _timed_eval(model: Any, data: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    # warm-up not timed
    for _ in range(TIMING_WARMUP):
        fb.evaluate_model(model, data)
    trials: list[tuple[dict[str, float], dict[str, Any]]] = []
    for _ in range(TIMING_TRIALS):
        with ResourceMonitor(sample_interval=0.005) as mon:
            metrics = fb.evaluate_model(model, data)
        trials.append((metrics, mon.as_dict()))
    n = int(len(data["src"]))
    walls = [float(m["wall_seconds"]) for _, m in trials]
    cpus = [float(m["cpu_seconds"]) for _, m in trials]
    rss = [m.get("peak_sampled_rss_bytes") for _, m in trials]
    rss_valid = [float(x) for x in rss if x is not None]
    timing = {
        "n_examples": n, "warmup_trials": TIMING_WARMUP, "timed_trials": TIMING_TRIALS,
        "wall_trial_seconds": walls, "cpu_trial_seconds": cpus,
        "wall_seconds_per_sample": float(np.median(walls) / n),
        "cpu_seconds_per_sample": float(np.median(cpus) / n),
        "peak_sampled_rss_bytes_median": (float(np.median(rss_valid)) if rss_valid else None),
    }
    return trials[-1][0], timing


def run_child(arm: str, kind: str, seed: int) -> dict[str, Any]:
    train_data, eval_sets = _build_data(seed, arm)
    cfg = dict(TRAIN_CFG)
    cfg.update(MODEL_CFG[kind])
    curve_evals = {CURVE_SPLIT: eval_sets[CURVE_SPLIT]}
    with ResourceMonitor(sample_interval=0.005) as mon:
        model, info = fb.train_fcll_model(kind, train_data, curve_evals, cfg, seed)
    train_measured = mon.as_dict()

    final_eval: dict[str, dict[str, float]] = {}
    timing: dict[str, dict[str, Any]] = {}
    for name in EVAL_NAMES:
        met, tim = _timed_eval(model, eval_sets[name])
        final_eval[name] = met
        timing[name] = tim

    history = info["history"]
    epoch_acc = [float(rec["eval"][CURVE_SPLIT]["exact_acc"])
                 for rec in history if int(rec["epoch"]) >= 1]
    seen_auc = float(np.mean(epoch_acc)) if epoch_acc else 0.0
    first_reach = {str(thr): _first_reach(history, CURVE_SPLIT, thr)
                   for thr in FIRST_REACH_THRESHOLDS}

    train_x = fb.collect_encoder_representations(model, train_data)
    probe: dict[str, Any] = {}
    for name in EVAL_NAMES:
        ev_x = fb.collect_encoder_representations(model, eval_sets[name])
        p = fb.linear_probe_accuracy(
            train_x, train_data["tgt"][:, 0], ev_x, eval_sets[name]["tgt"][:, 0])
        p["model_exact_acc"] = float(final_eval[name]["exact_acc"])
        p["model_token_acc"] = float(final_eval[name]["token_acc"])
        probe[name] = p

    n_abl = min(UNIT_ABLATION_EXAMPLES, int(len(eval_sets[UNIT_ABLATION_SPLIT]["src"])))
    abl_data = dict(eval_sets[UNIT_ABLATION_SPLIT])
    abl_data["src"] = eval_sets[UNIT_ABLATION_SPLIT]["src"][:n_abl]
    abl_data["tgt"] = eval_sets[UNIT_ABLATION_SPLIT]["tgt"][:n_abl]
    ablation = fb.unit_deletion_ablation(model, abl_data)
    ablation["split"] = UNIT_ABLATION_SPLIT
    ablation["n_examples"] = int(n_abl)

    data_meta = {
        "train": fcll.data_summary(train_data),
        "eval": {name: fcll.data_summary(eval_sets[name]) for name in EVAL_NAMES},
    }
    return {
        "arm": arm, "kind": kind, "seed": int(seed), "config": cfg,
        "data": data_meta,
        "params": info["params"], "model_bytes": info["model_bytes"],
        "steps": info["steps"], "epochs": info["epochs"],
        "training_examples": info["training_examples"],
        "training_data_bytes": info["training_data_bytes"],
        "examples_seen": info["examples_seen"],
        "logical_update_writes": info["logical_update_writes"],
        "train_wall_seconds": float(train_measured["wall_seconds"]),
        "train_cpu_seconds": float(train_measured["cpu_seconds"]),
        "train_peak_rss_bytes": train_measured.get("peak_sampled_rss_bytes"),
        "train_rss_delta_bytes": train_measured.get("rss_delta_bytes"),
        "train_wall_seconds_inner": float(info["train_wall_seconds"]),
        "train_cpu_seconds_inner": float(info["train_cpu_seconds"]),
        "final_train_loss": float(info["final_train_loss"]),
        "final_train_exact_acc": float(info["final_train_exact_acc"]),
        "final_train_token_acc": float(info["final_train_token_acc"]),
        "final_eval": final_eval,
        "inference_timing": timing,
        "history": history,
        "curve_eval_split": CURVE_SPLIT,
        "seen_auc": seen_auc,
        "first_reach": first_reach,
        "probe_first_token": probe,
        "unit_ablation": ablation,
        "energy_joules": None,
    }


def _spawn_child(arm: str, kind: str, seed: int, tmpdir: str) -> dict[str, Any]:
    out_path = Path(tmpdir) / f"{arm}_{kind}_{seed}.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child",
           arm, kind, str(seed), str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"child failed arm={arm} kind={kind} seed={seed} rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
        )
    return json.loads(out_path.read_text(encoding="utf-8"))


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in values], dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0)), "n": int(len(arr))}


def _opt_stats(values: list[float | None]) -> dict[str, Any]:
    arr = [float(v) for v in values if v is not None]
    if not arr:
        return {"mean": None, "sd": None, "n": 0}
    return _stats(arr)


def _summarize(records: list[dict[str, Any]], seeds: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    summary: dict[str, Any] = {}
    for arm in ARMS:
        summary[arm] = {}
        for kind in MODEL_KINDS:
            rs = [r for r in records if r["arm"] == arm and r["kind"] == kind]
            assert len(rs) == len(seeds)
            first_reach = {}
            for thr in FIRST_REACH_THRESHOLDS:
                reached = [r["first_reach"][str(thr)] for r in rs
                           if r["first_reach"][str(thr)] is not None]
                first_reach[str(thr)] = {
                    "seeds_reached": len(reached), "seeds_total": len(rs),
                    "mean_epoch_if_reached": (float(np.mean([x["epoch"] for x in reached]))
                                              if reached else None),
                    "mean_step_if_reached": (float(np.mean([x["step"] for x in reached]))
                                             if reached else None),
                }
            summary[arm][kind] = {
                "n_seeds": len(rs), "params": rs[0]["params"],
                "model_bytes": rs[0]["model_bytes"], "steps": rs[0]["steps"],
                "training_examples": rs[0]["training_examples"],
                "training_data_bytes": rs[0]["training_data_bytes"],
                "examples_seen": rs[0]["examples_seen"],
                "logical_update_writes": rs[0]["logical_update_writes"],
                "final_train_exact_acc": _stats([r["final_train_exact_acc"] for r in rs]),
                "train_wall_seconds": _stats([r["train_wall_seconds"] for r in rs]),
                "train_cpu_seconds": _stats([r["train_cpu_seconds"] for r in rs]),
                "train_peak_rss_bytes": _opt_stats([r["train_peak_rss_bytes"] for r in rs]),
                "seen_auc": _stats([r["seen_auc"] for r in rs]),
                "first_reach": first_reach,
                "final_eval": {
                    name: {
                        metric: _stats([r["final_eval"][name][metric] for r in rs])
                        for metric in ("exact_acc", "token_acc", "loss")
                    } for name in EVAL_NAMES
                },
                "inference_wall_seconds_per_sample": {
                    name: _stats([r["inference_timing"][name]["wall_seconds_per_sample"]
                                  for r in rs]) for name in EVAL_NAMES
                },
                "inference_cpu_seconds_per_sample": {
                    name: _stats([r["inference_timing"][name]["cpu_seconds_per_sample"]
                                  for r in rs]) for name in EVAL_NAMES
                },
                "probe_first_token": {
                    name: {
                        "accuracy": _opt_stats([r["probe_first_token"][name]["accuracy"]
                                                for r in rs]),
                        "coverage": _stats([r["probe_first_token"][name]["coverage"]
                                            for r in rs]),
                    } for name in EVAL_NAMES
                },
                "unit_ablation": {
                    "unit_kind": rs[0]["unit_ablation"]["unit_kind"],
                    "n_units_tested": rs[0]["unit_ablation"]["n_units_tested"],
                    "n_examples": rs[0]["unit_ablation"]["n_examples"],
                    "baseline_exact_acc": _stats(
                        [r["unit_ablation"]["baseline_exact_acc"] for r in rs]),
                    "mean_drop": _stats([r["unit_ablation"]["mean_drop"] for r in rs]),
                    "max_drop": _stats([r["unit_ablation"]["max_drop"] for r in rs]),
                    "n_units_drop_gt_0": _stats(
                        [r["unit_ablation"]["n_units_drop_gt_0"] for r in rs]),
                    "n_units_drop_ge_0.05": _stats(
                        [r["unit_ablation"]["n_units_drop_ge_0.05"] for r in rs]),
                    "informative_seeds": int(sum(
                        1 for r in rs if r["unit_ablation"]["informative"])),
                },
            }

    paired: dict[str, Any] = {}
    for kind in MODEL_KINDS:
        std_by_seed = {r["seed"]: r for r in records
                       if r["arm"] == "std" and r["kind"] == kind}
        cov_by_seed = {r["seed"]: r for r in records
                       if r["arm"] == "cover" and r["kind"] == kind}
        assert set(std_by_seed) == set(cov_by_seed) == set(seeds)
        splits = {}
        for name in EVAL_NAMES:
            diffs = [cov_by_seed[s]["final_eval"][name]["exact_acc"]
                     - std_by_seed[s]["final_eval"][name]["exact_acc"] for s in seeds]
            splits[name] = _stats(diffs)
        paired[kind] = splits

    diagnostic: dict[str, Any] = {
        "primary_model": "tiny_transformer",
        "thresholds": dict(DIAG_THRESHOLDS),
        "note": ("label tests whether adding depths 3-4 at fixed 480-example budget "
                 "raises near (depths 3-4) accuracy by >=0.20 and reaches near>=0.80 "
                 "and extrap(depth 5)>=0.50 (means over seeds)"),
    }
    for kind in MODEL_KINDS:
        s = summary["std"][kind]["final_eval"]
        c = summary["cover"][kind]["final_eval"]
        near_std = s["near"]["exact_acc"]["mean"]
        near_cov = c["near"]["exact_acc"]["mean"]
        extrap_std = s["extrap"]["exact_acc"]["mean"]
        extrap_cov = c["extrap"]["exact_acc"]["mean"]
        near_gain = paired[kind]["near"]["mean"]
        extrap_gain = paired[kind]["extrap"]["mean"]
        if (near_gain >= DIAG_THRESHOLDS["near_gain_min"]
                and near_cov >= DIAG_THRESHOLDS["near_mastery"]
                and extrap_cov >= DIAG_THRESHOLDS["extrap_mastery"]):
            label = "coverage_supported"
        elif near_gain >= DIAG_THRESHOLDS["near_gain_min"]:
            label = "coverage_partial"
        else:
            label = "coverage_not_supported"
        diagnostic[kind] = {
            "std_near": near_std, "cover_near": near_cov, "near_gain": near_gain,
            "std_extrap": extrap_std, "cover_extrap": extrap_cov,
            "extrap_gain": extrap_gain, "label": label,
        }
    diagnostic["primary_label"] = diagnostic["tiny_transformer"]["label"]
    diagnostic["replication_label"] = diagnostic["dense_mlp"]["label"]
    return summary, {"paired_cover_minus_std": paired, "diagnostic": diagnostic}


def _run_mode(mode: str, seeds: list[int], out_path: Path, log_path: Path,
              protocol_commit: str | None) -> int:
    records: list[dict[str, Any]] = []
    log_lines: list[str] = []
    t_start = time.time()

    def log(line: str) -> None:
        print(line, flush=True)
        log_lines.append(line)

    try:
        with tempfile.TemporaryDirectory(prefix="fcll_stage1_") as tmpdir:
            for arm in ARMS:
                for kind in MODEL_KINDS:
                    for seed in seeds:
                        rec = _spawn_child(arm, kind, seed, tmpdir)
                        records.append(rec)
                        ev = {k: round(float(v["exact_acc"]), 3)
                              for k, v in rec["final_eval"].items()}
                        log(f"[{mode}] {arm}/{kind}/seed{seed}: wall="
                            f"{rec['train_wall_seconds']:.2f}s seen_auc="
                            f"{rec['seen_auc']:.3f} eval={ev} "
                            f"probe={ {k: (None if v['accuracy'] is None else round(v['accuracy'], 3)) for k, v in rec['probe_first_token'].items()} }")
    except Exception as exc:
        log_lines.append(f"ERROR: {exc!r}")
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        raise

    summary, extra = _summarize(records, seeds)
    elapsed = float(time.time() - t_start)
    output = {
        "stage": "cycle6_stage1_fcll_diagnostic",
        "protocol": "docs/STAGE1_PROTOCOL_FCLL.md",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_commit": protocol_commit,
        "mode": mode,
        "status": ("dev_only_development_run" if mode == "dev"
                   else "heldout_registered_protocol_completed"),
        "run_date": "2026-12-23",
        "seeds": list(seeds),
        "heldout_seeds_reserved_not_run": list(fcll.SEEDS_HELD_RESERVED) if mode == "dev" else [],
        "arms": {k: {"depths": list(v["depths"]), "n_examples": int(v["n_examples"])}
                 for k, v in ARMS.items()},
        "model_configs": MODEL_CFG, "training_config": TRAIN_CFG,
        "eval_specs": EVAL_SPECS, "curve_eval_split": CURVE_SPLIT,
        "unit_ablation_examples": UNIT_ABLATION_EXAMPLES,
        "timing_warmup": TIMING_WARMUP, "timing_trials": TIMING_TRIALS,
        "environment": environment_info(),
        "energy_joules": None, "energy_note": ENERGY_NOTE,
        "runtime_wall_seconds": elapsed,
        "summary": summary,
        "paired_cover_minus_std": extra["paired_cover_minus_std"],
        "diagnostic": extra["diagnostic"],
        "records": records,
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    log_lines.append(f"wrote {out_path} in {elapsed:.1f}s")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        if len(sys.argv) != 6:
            raise SystemExit("usage: --child ARM MODEL SEED OUT_JSON")
        arm, kind, seed_s, out_s = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
        record = run_child(arm, kind, int(seed_s))
        Path(out_s).write_text(json.dumps(record), encoding="utf-8")
        return 0

    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "dev":
        seeds = SEEDS_DEV
        protocol_commit = sys.argv[2] if len(sys.argv) > 2 else None
        out_path = ROOT / "results" / "fcll_stage1_dev.json"
        log_path = ROOT / "results" / "fcll_stage1_dev.log"
    elif mode == "heldout":
        if len(sys.argv) < 3:
            raise SystemExit("heldout mode requires explicit <protocol_commit> argument")
        protocol_commit = sys.argv[2]
        seeds = SEEDS_HELD
        out_path = ROOT / "results" / "fcll_stage1_results.json"
        log_path = ROOT / "results" / "fcll_stage1_heldout.log"
    else:
        raise SystemExit("usage: run_fcll_stage1.py dev [commit] | heldout <protocol_commit>")
    return _run_mode(mode, seeds, out_path, log_path, protocol_commit)


if __name__ == "__main__":
    raise SystemExit(main())
