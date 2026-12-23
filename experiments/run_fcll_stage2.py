"""Cycle 6 Stage 2 - FCLL data / optimization-step scaling diagnostic.

Protocol: docs/STAGE2_PROTOCOL_FCLL.md (registered before fresh held-out seeds
771-775 are generated or run). Dev seeds 60-62 only during development.

Usage:
  python experiments/run_fcll_stage2.py dev [protocol_commit] [--workers N]
  python experiments/run_fcll_stage2.py heldout <protocol_commit> [--workers N]
Child mode (spawned once per arm x model x seed):
  python experiments/run_fcll_stage2.py --child ARM MODEL SEED OUT_JSON
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import concurrent.futures
import json
import math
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
import torch
import torch.nn.functional as F

from freefall_origin import fcll
from freefall_origin import fcll_baselines as fb
from freefall_origin.resources import ResourceMonitor, environment_info

PROTOCOL_VERSION = "fcll-stage2-scaling-v1"
SEEDS_DEV = [60, 61, 62]
SEEDS_HELD = [771, 772, 773, 774, 775]
assert SEEDS_DEV == list(fcll.SEEDS_DEV)
assert SEEDS_HELD == list(fcll.SEEDS_HELD_RESERVED_STAGE2)

# All arms train on the same depth coverage (depths 0-4); only data quantity
# and epoch count (hence optimizer steps and examples seen) vary.
ARMS: dict[str, dict[str, Any]] = {
    "base": {"n_examples": 480, "epochs": 30, "depths": (0, 1, 2, 3, 4)},
    "data30_1ep": {"n_examples": 14400, "epochs": 1, "depths": (0, 1, 2, 3, 4)},
    "steps4": {"n_examples": 480, "epochs": 120, "depths": (0, 1, 2, 3, 4)},
    "data4": {"n_examples": 1920, "epochs": 30, "depths": (0, 1, 2, 3, 4)},
    "data15": {"n_examples": 7200, "epochs": 8, "depths": (0, 1, 2, 3, 4)},
}
MODEL_KINDS = ["tiny_transformer", "dense_mlp"]
MODEL_CFG: dict[str, dict[str, Any]] = {
    "tiny_transformer": {"d_model": 48, "nhead": 4, "ff": 96, "layers": 1, "max_len": 96},
    "dense_mlp": {"d_model": 48, "hidden": 96, "max_len": 96},
}
TRAIN_CFG: dict[str, Any] = {
    "batch_size": 32, "lr": 0.003, "weight_decay": 0.0, "threads": 1,
}
EVAL_SPECS: dict[str, dict[str, Any]] = {
    "seen": {"split": "seen_depth", "n_examples": 64, "depths": (0, 1, 2), "renamed": False},
    "near": {"split": "unseen_depth", "n_examples": 64, "depths": (3, 4), "renamed": False},
    "extrap": {"split": "extrap_depth", "n_examples": 64, "depths": (5,), "renamed": False},
    "renamed": {"split": "renamed_words", "n_examples": 64, "depths": (0, 1, 2), "renamed": True},
}
EVAL_NAMES = list(EVAL_SPECS)
MILESTONES = [450, 1800]
FIRST_REACH_THRESHOLDS = (0.50, 0.80, 0.95)
DIAG_THRESHOLDS = {"near_gain_min": 0.20, "near_mastery": 0.80, "extrap_mastery": 0.50}
ENERGY_NOTE = "energy not instrumented; recorded null"
BATCH_SIZE = 32


def arm_steps(arm: str) -> int:
    spec = ARMS[arm]
    batches = int(math.ceil(int(spec["n_examples"]) / BATCH_SIZE))
    return int(batches * int(spec["epochs"]))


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


def _train_meta(data: dict[str, Any]) -> dict[str, Any]:
    meta = fcll.data_summary(data)
    src_keys = [tuple(t) for t in data["src_tokens"]]
    meta["unique_src"] = int(len(set(src_keys)))
    by_depth: dict[int, set[tuple[str, ...]]] = {}
    for key, dep in zip(src_keys, data["depths"]):
        by_depth.setdefault(int(dep), set()).add(key)
    meta["unique_src_by_depth"] = {str(d): int(len(v)) for d, v in sorted(by_depth.items())}
    return meta


def _evaluate_all(model: Any, eval_sets: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {name: fb.evaluate_model(model, eval_sets[name]) for name in EVAL_NAMES}


def _first_reach_from_milestones(milestones: list[dict[str, Any]], split: str,
                                  threshold: float) -> dict[str, int] | None:
    for rec in milestones:
        if rec["eval"][split]["exact_acc"] >= threshold:
            return {"step": int(rec["step"]), "epoch": int(rec["epoch"])}
    return None


def run_child(arm: str, kind: str, seed: int) -> dict[str, Any]:
    torch.set_num_threads(int(TRAIN_CFG["threads"]))
    train_data, eval_sets = _build_data(seed, arm)
    cfg: dict[str, Any] = dict(MODEL_CFG[kind])
    cfg.update(dict(TRAIN_CFG))
    torch.manual_seed(fb.BASE_MODEL + int(seed))
    model = fb.build_model(kind, train_data["vocab"].size, cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(
        model.parameters(), lr=float(TRAIN_CFG["lr"]),
        weight_decay=float(TRAIN_CFG["weight_decay"]))
    src_all = torch.from_numpy(train_data["src"]).long()
    tgt_all = torch.from_numpy(train_data["tgt"]).long()
    n = int(len(src_all))
    epochs = int(ARMS[arm]["epochs"])
    shuffle_rng = np.random.default_rng(fb.BASE_MODEL + 700 + int(seed))
    steps = 0
    train_wall = 0.0
    train_cpu = 0.0
    last_epoch_loss = float("nan")
    epoch_losses: list[float] = []
    pending = list(MILESTONES)
    milestones: list[dict[str, Any]] = []
    with ResourceMonitor(sample_interval=0.005) as mon:
        for epoch in range(1, epochs + 1):
            model.train()
            perm = shuffle_rng.permutation(n)
            losses: list[float] = []
            t0 = time.perf_counter()
            c0 = time.process_time()
            for start in range(0, n, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]
                src = src_all[idx]
                tgt = tgt_all[idx]
                tgt_in = fb._tgt_in_from_tgt(tgt)
                opt.zero_grad(set_to_none=True)
                logits = model(src, tgt_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                    ignore_index=fcll.PAD)
                loss.backward()
                opt.step()
                steps += 1
                losses.append(float(loss.item()))
            train_wall += time.perf_counter() - t0
            train_cpu += time.process_time() - c0
            last_epoch_loss = float(np.mean(losses)) if losses else float("nan")
            epoch_losses.append(last_epoch_loss)
            while pending and pending[0] <= steps:
                milestone = int(pending.pop(0))
                ev = _evaluate_all(model, eval_sets)
                milestones.append({
                    "milestone_step": milestone, "step": int(steps), "epoch": int(epoch),
                    "train_loss_epoch": last_epoch_loss, "eval": ev,
                })
    train_measured = mon.as_dict()
    if int(steps) != arm_steps(arm):
        raise RuntimeError(f"step mismatch arm={arm}: got {steps}, expected {arm_steps(arm)}")
    final_eval = _evaluate_all(model, eval_sets)
    if milestones:
        milestones[-1]["final_matches"] = True
    train_eval = fb.evaluate_model(model, train_data)
    first_reach = {
        split: {str(thr): _first_reach_from_milestones(milestones, split, thr)
                for thr in FIRST_REACH_THRESHOLDS}
        for split in EVAL_NAMES
    }
    data_meta = {
        "train": _train_meta(train_data),
        "eval": {name: fcll.data_summary(eval_sets[name]) for name in EVAL_NAMES},
    }
    return {
        "arm": arm, "kind": kind, "seed": int(seed),
        "config": cfg,
        "data": data_meta,
        "params": params, "model_bytes": int(4 * params),
        "steps": int(steps), "epochs": epochs, "batch_size": BATCH_SIZE,
        "training_examples": n,
        "training_data_bytes": int(train_data["input_bytes"]),
        "examples_seen": int(steps * BATCH_SIZE),
        "logical_update_writes": int(steps * params * 3),
        "train_wall_seconds": float(train_measured["wall_seconds"]),
        "train_cpu_seconds": float(train_measured["cpu_seconds"]),
        "train_peak_rss_bytes": train_measured.get("peak_sampled_rss_bytes"),
        "train_rss_delta_bytes": train_measured.get("rss_delta_bytes"),
        "train_wall_seconds_inner": float(train_wall),
        "train_cpu_seconds_inner": float(train_cpu),
        "final_train_loss": float(last_epoch_loss),
        "final_train_exact_acc": float(train_eval["exact_acc"]),
        "final_train_token_acc": float(train_eval["token_acc"]),
        "final_eval": final_eval,
        "milestones": milestones,
        "first_reach": first_reach,
        "epoch_train_losses": epoch_losses,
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


def outcome_for(near_arm: float, near_gain: float, extrap_arm: float) -> str:
    if near_gain >= DIAG_THRESHOLDS["near_gain_min"] and near_arm >= DIAG_THRESHOLDS["near_mastery"] \
            and extrap_arm >= DIAG_THRESHOLDS["extrap_mastery"]:
        return "supported"
    if near_gain >= DIAG_THRESHOLDS["near_gain_min"]:
        return "partial"
    return "not_supported"


def _summarize(records: list[dict[str, Any]], seeds: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    summary: dict[str, Any] = {}
    for arm in ARMS:
        summary[arm] = {}
        for kind in MODEL_KINDS:
            rs = [r for r in records if r["arm"] == arm and r["kind"] == kind]
            assert len(rs) == len(seeds)
            ms_steps = [int(m["step"]) for m in rs[0]["milestones"]]
            milestone_summary: list[dict[str, Any]] = []
            for mi, mstep in enumerate(ms_steps):
                ev_summary = {}
                for split in EVAL_NAMES:
                    ev_summary[split] = {
                        metric: _stats([r["milestones"][mi]["eval"][split][metric] for r in rs])
                        for metric in ("exact_acc", "token_acc", "loss")
                    }
                milestone_summary.append({
                    "milestone_step": int(rs[0]["milestones"][mi]["milestone_step"]),
                    "step": int(mstep),
                    "epoch": int(rs[0]["milestones"][mi]["epoch"]),
                    "eval": ev_summary,
                })
            first_reach: dict[str, Any] = {}
            for split in EVAL_NAMES:
                first_reach[split] = {}
                for thr in FIRST_REACH_THRESHOLDS:
                    reached = [r["first_reach"][split][str(thr)] for r in rs
                               if r["first_reach"][split][str(thr)] is not None]
                    first_reach[split][str(thr)] = {
                        "seeds_reached": len(reached), "seeds_total": len(rs),
                        "mean_step_if_reached": (float(np.mean([x["step"] for x in reached]))
                                                 if reached else None),
                        "mean_epoch_if_reached": (float(np.mean([x["epoch"] for x in reached]))
                                                  if reached else None),
                    }
            summary[arm][kind] = {
                "n_seeds": len(rs),
                "params": rs[0]["params"], "model_bytes": rs[0]["model_bytes"],
                "steps": rs[0]["steps"], "epochs": rs[0]["epochs"],
                "training_examples": rs[0]["training_examples"],
                "training_data_bytes": _stats([r["training_data_bytes"] for r in rs]),
                "examples_seen": rs[0]["examples_seen"],
                "logical_update_writes": rs[0]["logical_update_writes"],
                "unique_src": _stats([r["data"]["train"]["unique_src"] for r in rs]),
                "final_train_loss": _stats([r["final_train_loss"] for r in rs]),
                "final_train_exact_acc": _stats([r["final_train_exact_acc"] for r in rs]),
                "final_train_token_acc": _stats([r["final_train_token_acc"] for r in rs]),
                "train_wall_seconds": _stats([r["train_wall_seconds"] for r in rs]),
                "train_cpu_seconds": _stats([r["train_cpu_seconds"] for r in rs]),
                "train_peak_rss_bytes": _opt_stats([r["train_peak_rss_bytes"] for r in rs]),
                "final_eval": {
                    name: {
                        metric: _stats([r["final_eval"][name][metric] for r in rs])
                        for metric in ("exact_acc", "token_acc", "loss")
                    } for name in EVAL_NAMES
                },
                "milestones": milestone_summary,
                "first_reach": first_reach,
            }

    paired: dict[str, Any] = {}
    for kind in MODEL_KINDS:
        base_by_seed = {r["seed"]: r for r in records
                        if r["arm"] == "base" and r["kind"] == kind}
        assert set(base_by_seed) == set(seeds)
        paired[kind] = {}
        for arm in ARMS:
            if arm == "base":
                continue
            arm_by_seed = {r["seed"]: r for r in records
                           if r["arm"] == arm and r["kind"] == kind}
            assert set(arm_by_seed) == set(seeds)
            splits: dict[str, Any] = {}
            for name in EVAL_NAMES:
                splits[name] = {}
                for metric in ("exact_acc", "token_acc", "loss"):
                    diffs = [arm_by_seed[s]["final_eval"][name][metric]
                             - base_by_seed[s]["final_eval"][name][metric] for s in seeds]
                    splits[name][metric] = _stats(diffs)
            paired[kind][arm] = splits

    diagnostic: dict[str, Any] = {
        "primary_arm": "data15",
        "step_control_arm": "steps4",
        "fixed_steps_diversity_arm": "data30_1ep",
        "intermediate_arm": "data4",
        "thresholds": dict(DIAG_THRESHOLDS),
        "labels": ("supported iff near_gain>=0.20 and near_arm>=0.80 and extrap_arm>=0.50; "
                   "partial iff near_gain>=0.20 only; not_supported otherwise (seed means)"),
        "models": {},
    }
    for kind in MODEL_KINDS:
        model_diag: dict[str, Any] = {}
        b = summary["base"][kind]["final_eval"]
        near_base = b["near"]["exact_acc"]["mean"]
        extrap_base = b["extrap"]["exact_acc"]["mean"]
        for arm in ARMS:
            if arm == "base":
                continue
            s = summary[arm][kind]["final_eval"]
            near_arm = s["near"]["exact_acc"]["mean"]
            extrap_arm = s["extrap"]["exact_acc"]["mean"]
            near_gain = paired[kind][arm]["near"]["exact_acc"]["mean"]
            extrap_gain = paired[kind][arm]["extrap"]["exact_acc"]["mean"]
            outcome = outcome_for(near_arm, near_gain, extrap_arm)
            model_diag[arm] = {
                "near_base": near_base, "near_arm": near_arm, "near_gain": near_gain,
                "extrap_base": extrap_base, "extrap_arm": extrap_arm,
                "extrap_gain": extrap_gain, "outcome": outcome,
                "label": f"{arm}_{outcome}",
            }
        diagnostic["models"][kind] = model_diag
        diagnostic[f"{kind}_primary_label"] = model_diag["data15"]["label"]
        diagnostic[f"{kind}_steps_label"] = model_diag["steps4"]["label"]
        diagnostic[f"{kind}_short_diverse_label"] = model_diag["data30_1ep"]["label"]
        diagnostic[f"{kind}_data4_label"] = model_diag["data4"]["label"]
    diagnostic["primary_label"] = diagnostic["models"]["tiny_transformer"]["data15"]["label"]
    diagnostic["replication_label"] = diagnostic["models"]["dense_mlp"]["data15"]["label"]
    return summary, {"paired_vs_base": paired, "diagnostic": diagnostic}


def _run_mode(mode: str, seeds: list[int], out_path: Path, log_path: Path,
              protocol_commit: str | None, workers: int) -> int:
    log_lines: list[str] = []
    records: list[dict[str, Any]] = []
    t_start = time.time()

    def log(line: str) -> None:
        print(line, flush=True)
        log_lines.append(line)

    tasks = [(arm, kind, seed) for arm in ARMS for kind in MODEL_KINDS for seed in seeds]
    try:
        with tempfile.TemporaryDirectory(prefix="fcll_stage2_") as tmpdir:
            if workers <= 1:
                produced = [_spawn_child(a, k, s, tmpdir) for a, k, s in tasks]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [ex.submit(_spawn_child, a, k, s, tmpdir) for a, k, s in tasks]
                    produced = [f.result() for f in futs]
            for rec in produced:
                records.append(rec)
                ev = {k: round(float(v["exact_acc"]), 3)
                      for k, v in rec["final_eval"].items()}
                log(f"[{mode}] {rec['arm']}/{rec['kind']}/seed{rec['seed']}: "
                    f"steps={rec['steps']} wall={rec['train_wall_seconds']:.1f}s "
                    f"train={rec['final_train_exact_acc']:.3f} eval={ev}")
    except Exception as exc:
        log_lines.append(f"ERROR: {exc!r}")
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        raise

    summary, extra = _summarize(records, seeds)
    elapsed = float(time.time() - t_start)
    output = {
        "stage": "cycle6_stage2_fcll_scaling_diagnostic",
        "protocol": "docs/STAGE2_PROTOCOL_FCLL.md",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_commit": protocol_commit,
        "mode": mode,
        "status": ("dev_only_development_run" if mode == "dev"
                   else "heldout_registered_protocol_completed"),
        "run_date": "2026-12-23",
        "seeds": list(seeds),
        "heldout_seeds_reserved_not_run": (list(fcll.SEEDS_HELD_RESERVED_STAGE2)
                                            if mode == "dev" else []),
        "arms": {k: {"depths": list(v["depths"]), "n_examples": int(v["n_examples"]),
                     "epochs": int(v["epochs"]), "steps": arm_steps(k)}
                 for k, v in ARMS.items()},
        "model_configs": MODEL_CFG, "training_config": TRAIN_CFG,
        "eval_specs": EVAL_SPECS, "milestones": MILESTONES,
        "first_reach_thresholds": list(FIRST_REACH_THRESHOLDS),
        "workers": int(workers),
        "environment": environment_info(),
        "energy_joules": None, "energy_note": ENERGY_NOTE,
        "runtime_wall_seconds": elapsed,
        "summary": summary,
        "paired_vs_base": extra["paired_vs_base"],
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
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["dev", "heldout"])
    parser.add_argument("commit", nargs="?", default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "dev":
        seeds = SEEDS_DEV
        out_path = ROOT / "results" / "fcll_stage2_dev.json"
        log_path = ROOT / "results" / "fcll_stage2_dev.log"
    else:
        if args.commit is None:
            raise SystemExit("heldout mode requires explicit <protocol_commit>")
        seeds = SEEDS_HELD
        out_path = ROOT / "results" / "fcll_stage2_results.json"
        log_path = ROOT / "results" / "fcll_stage2_heldout.log"
    return _run_mode(args.mode, seeds, out_path, log_path, args.commit, max(1, args.workers))


if __name__ == "__main__":
    raise SystemExit(main())
