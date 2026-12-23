"""Cycle 6 Stage 0 — FCLL testbed sanity on dev seeds 60-62 only.

No held-out seeds, no H15 hypothesis/protocol, no capability claim.
Writes results/fcll_stage0_dev.json. See docs/CYCLE6_PLAN.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from freefall_origin import fcll
from freefall_origin import fcll_baselines as fb
from freefall_origin.resources import ResourceMonitor, environment_info

SEEDS = [60, 61, 62]
assert SEEDS == list(fcll.SEEDS_DEV)

BASE_CFG: dict[str, dict[str, Any]] = {
    "greeting_sanity": {"epochs": 12, "batch_size": 16, "lr": 0.01},
    "rule_induction": {"epochs": 40, "batch_size": 32, "lr": 0.003},
    "compositional_commands": {"epochs": 30, "batch_size": 32, "lr": 0.003},
}
MODEL_CFG: dict[str, dict[str, Any]] = {
    "tiny_transformer": {"d_model": 48, "nhead": 4, "ff": 96, "layers": 1},
    "dense_mlp": {"d_model": 48, "hidden": 96},
}
PRIMARY_EVAL = {
    "greeting_sanity": "eval",
    "rule_induction": "eval",
    "compositional_commands": "seen",
}
THRESHOLDS = (0.95, 0.99)


def _build(task: str, seed: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if task == "greeting_sanity":
        return (fcll.make_greeting_data(seed, "train"),
                {"eval": fcll.make_greeting_data(seed, "eval")})
    if task == "rule_induction":
        train = fcll.make_rule_induction_data(seed, "train", n_episodes=256, k_demos=3)
        evals = {
            "eval": fcll.make_rule_induction_data(seed, "eval", n_episodes=64, k_demos=3),
            fcll.HELD_RULE_SPLIT: fcll.make_rule_induction_data(
                seed, fcll.HELD_RULE_SPLIT, n_episodes=64, k_demos=3),
        }
        return train, evals
    if task == "compositional_commands":
        train = fcll.make_command_data(seed, "train", n_examples=384, depths=(0, 1, 2))
        evals = {
            "seen": fcll.make_command_data(seed, "seen_depth", n_examples=64, depths=(0, 1, 2)),
            "unseen": fcll.make_command_data(seed, "unseen_depth", n_examples=64, depths=(3, 4)),
            "renamed": fcll.make_command_data(
                seed, "renamed_words", n_examples=64, depths=(0, 1, 2), renamed=True),
        }
        return train, evals
    raise ValueError(task)


def _first_reach(history: list[dict[str, Any]], split: str, threshold: float) -> dict[str, int] | None:
    for rec in history:
        if rec["eval"][split]["exact_acc"] >= threshold:
            return {"step": int(rec["step"]), "epoch": int(rec["epoch"])}
    return None


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=0))}


def main() -> int:
    runs: dict[str, list[dict[str, Any]]] = {task: [] for task in BASE_CFG}
    data_summaries: dict[str, Any] = {}
    for task in BASE_CFG:
        for seed in SEEDS:
            train, evals = _build(task, seed)
            if seed == SEEDS[0]:
                data_summaries[task] = {
                    "train": fcll.data_summary(train),
                    "eval": {k: fcll.data_summary(v) for k, v in evals.items()},
                }
            for kind in fb.MODEL_KINDS:
                cfg: dict[str, Any] = dict(BASE_CFG[task])
                cfg.update(MODEL_CFG[kind])
                cfg.update({"max_len": 96, "threads": 1, "weight_decay": 0.0})
                with ResourceMonitor(sample_interval=0.005) as mon:
                    _, info = fb.train_fcll_model(kind, train, evals, cfg, seed)
                measured = mon.as_dict()
                history = info["history"]
                rec = {
                    "task": task, "kind": kind, "seed": seed,
                    "params": info["params"], "model_bytes": info["model_bytes"],
                    "steps": info["steps"], "epochs": info["epochs"],
                    "batch_size": info["batch_size"],
                    "training_examples": info["training_examples"],
                    "training_data_bytes": info["training_data_bytes"],
                    "examples_seen": info["examples_seen"],
                    "logical_update_writes": info["logical_update_writes"],
                    "final_train_loss": info["final_train_loss"],
                    "train_exact_acc": info["final_train_exact_acc"],
                    "train_token_acc": info["final_train_token_acc"],
                    "eval": info["final_eval"],
                    "first_reach": {
                        split: {str(thr): _first_reach(history, split, thr) for thr in THRESHOLDS}
                        for split in evals
                    },
                    "train_wall_seconds_inner": info["train_wall_seconds"],
                    "train_cpu_seconds_inner": info["train_cpu_seconds"],
                    "measured": measured,
                    "config": info["config"],
                    "history": history,
                }
                runs[task].append(rec)
                ev_txt = " ".join(f"{k}={v['exact_acc']:.3f}" for k, v in info["final_eval"].items())
                print(f"{task}/{kind}/seed{seed}: train={info['final_train_exact_acc']:.3f} "
                      f"{ev_txt} wall={measured['wall_seconds']:.2f}s", flush=True)

    summary: dict[str, Any] = {}
    for task, records in runs.items():
        summary[task] = {}
        for kind in fb.MODEL_KINDS:
            rs = [r for r in records if r["kind"] == kind]
            splits = list(rs[0]["eval"].keys())
            primary = PRIMARY_EVAL[task]
            per_split = {}
            for split in splits:
                per_split[split] = {
                    "exact_acc": _stats([r["eval"][split]["exact_acc"] for r in rs]),
                    "token_acc": _stats([r["eval"][split]["token_acc"] for r in rs]),
                    "loss": _stats([r["eval"][split]["loss"] for r in rs]),
                    "first_reach": {},
                }
                for thr in THRESHOLDS:
                    reached = [r["first_reach"][split][str(thr)] for r in rs
                               if r["first_reach"][split][str(thr)] is not None]
                    per_split[split]["first_reach"][str(thr)] = {
                        "seeds_reached": len(reached), "seeds_total": len(rs),
                        "mean_epoch_if_reached": (float(np.mean([x["epoch"] for x in reached]))
                                                  if reached else None),
                        "mean_step_if_reached": (float(np.mean([x["step"] for x in reached]))
                                                 if reached else None),
                    }
            summary[task][kind] = {
                "params": rs[0]["params"], "model_bytes": rs[0]["model_bytes"],
                "steps": rs[0]["steps"], "epochs": rs[0]["epochs"],
                "training_examples": rs[0]["training_examples"],
                "training_data_bytes": rs[0]["training_data_bytes"],
                "examples_seen": rs[0]["examples_seen"],
                "logical_update_writes": rs[0]["logical_update_writes"],
                "train_exact_acc": _stats([r["train_exact_acc"] for r in rs]),
                "train_wall_seconds": _stats([r["measured"]["wall_seconds"] for r in rs]),
                "train_cpu_seconds": _stats([r["measured"]["cpu_seconds"] for r in rs]),
                "train_peak_rss_bytes": _stats(
                    [float(r["measured"]["peak_sampled_rss_bytes"] or 0) for r in rs]),
                "train_wall_seconds_inner": _stats([r["train_wall_seconds_inner"] for r in rs]),
                "primary_split": primary,
                "splits": per_split,
            }

    output = {
        "stage": "cycle6_stage0_dev_sanity",
        "status": "sanity_only_no_capability_claim",
        "date": "2026-12-23",
        "seeds": SEEDS,
        "heldout_seeds_reserved_not_run": list(fcll.SEEDS_HELD_RESERVED),
        "environment": environment_info(),
        "energy_joules": None,
        "energy_note": "energy not instrumented on this CPU-only laptop; recorded null",
        "note": ("Stage 0 testbed sanity on dev seeds only. Fixed configs, no tuning, "
                 "no held-out seeds, no protocol, no capability claim."),
        "configs": {"base": BASE_CFG, "models": MODEL_CFG, "thresholds": list(THRESHOLDS)},
        "data_summaries_seed60": data_summaries,
        "summary": summary,
        "runs": runs,
    }
    out_path = ROOT / "results" / "fcll_stage0_dev.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
