"""E6: Natural eventized task — handwritten digits (sklearn.load_digits) classified
from sparse pixel events, evaluated with tuned one-pass dense baselines and
compute-/wall-time-matched comparisons.

Pre-declared protocol:
  * Dataset: sklearn's bundled UCI handwritten digits (1,797 8x8 images, labels 0-9).
  * Eventization: for each image, the 16 highest-intensity pixels fire as binary
    events in a 128-dim vector (first 64 dims are pixels, remaining 64 are zero).
  * Target: fixed random 8-of-128 sparse class code (one code per digit class).
  * Splits: stratified 75/25 train/test per seed. Dev seeds 0-2 select local
    (eta, theta) and dense Adam (batch size, lr) for each model; held-out seeds
    601-605 are report-only and were not used in selection or protocol tuning.
  * Baselines: dense linear (128->128, 16,512 params) and MLP-64 (16,576 params),
    trained for one pass (same samples) with BCE + Adam, plus compute-matched
    and wall-time-matched comparisons.
  * Protocol amendments (documented in docs/RESULTS.md and vault FAILURES.md):
    v1 fixed dense batch=256 (6 optimizer steps/pass), causing dev underfitting.
    v2 tuned dense batch/lr on dev seeds and ran held-out seeds 501-505; its
    wall-matched epoch curves did not fit a full epoch inside the local wall
    time. v3 (this script) defines wall-matched dense training on the largest
    training prefix that fits the local wall time, evaluated on fresh held-out
    seeds 601-605. Earlier JSON files are preserved separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freefall_origin.baselines import train_torch_model
from freefall_origin.generator import make_patterns
from freefall_origin.pgpan import evaluate_params, run_local_delta

D = 128
S_IN = 16
S_OUT = 8
CLASS_CODE_SEED = 9001
TEST_FRACTION = 0.25
DEV_SEEDS = [0, 1, 2]
HELDOUT_SEEDS = [601, 602, 603, 604, 605]
LOCAL_ETAS = [0.01, 0.02, 0.05, 0.1]
LOCAL_THETAS = [0.0, 0.05, 0.1, 0.2]
DENSE_LRS = [0.003, 0.01, 0.03, 0.1]
DENSE_BATCHES = [8, 32, 128, 256]
DENSE_MACS_PER_SAMPLE = {"linear_adam": 3 * D * D, "mlp64_adam": 6 * D * 64}


def load_eventized_digits():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    data = load_digits()
    images = data.data.astype(np.float32)
    labels = data.target.astype(np.int64)
    class_codes = make_patterns(K=10, D=D, s=S_OUT, seed=CLASS_CODE_SEED)
    return images, labels, class_codes, train_test_split


def eventize(images: np.ndarray) -> np.ndarray:
    idx = np.argpartition(images, -S_IN, axis=1)[:, -S_IN:]
    X = np.zeros((len(images), D), dtype=np.float32)
    rows = np.arange(len(images))[:, None]
    X[rows, idx] = 1.0
    return X


def make_data(seed: int, bundle=None) -> tuple[np.ndarray, ...]:
    if bundle is None:
        bundle = load_eventized_digits()
    images, labels, class_codes, split = bundle
    Xtr_img, Xte_img, ytr, yte = split(
        images, labels, test_size=TEST_FRACTION, random_state=1000 + seed, stratify=labels
    )
    rng = np.random.default_rng(seed * 100 + 17)
    perm = rng.permutation(len(Xtr_img))
    Xtr_img, ytr = Xtr_img[perm], ytr[perm]
    Xtr = eventize(Xtr_img)
    Xte = eventize(Xte_img)
    Ytr = class_codes[ytr]
    Yte = class_codes[yte]
    return Xtr, Ytr, Xte, Yte, ytr, yte


def summarize_seed(seed: int, bundle, local_cfg=None, dense_cfg=None) -> dict:
    Xtr, Ytr, Xte, Yte, _, _ = make_data(seed, bundle)
    if local_cfg is None:
        local_out = {}
        for eta in LOCAL_ETAS:
            for theta in LOCAL_THETAS:
                res = run_local_delta(Xtr, Ytr, D=D, eta=eta, theta=theta)
                local_out[f"eta={eta},theta={theta}"] = {
                    "eta": eta, "theta": theta,
                    "test": evaluate_params(Xte, Yte, res["W"], res["b"]),
                    "train": res["totals"],
                }
        return {"seed": seed, "local": local_out}

    eta, theta = local_cfg
    res = run_local_delta(Xtr, Ytr, D=D, eta=eta, theta=theta)
    rec: dict = {"seed": seed, "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
    rec["local"] = {
        "eta": eta, "theta": theta,
        "test": evaluate_params(Xte, Yte, res["W"], res["b"]),
        "train": res["totals"],
        "params": int(res["W"].size + res["b"].size),
        "gate_write_reduction_vs_ungated_possible": None,
    }
    rec["dense_one_pass"] = {}
    for label, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
        batch, lr = dense_cfg[label]
        rec["dense_one_pass"][label] = train_torch_model(
            Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=1, lr=lr, batch_size=batch,
            seed=seed, metric="topk")

    # Compute-matched: dense total training MACs <= local active-input forward MACs.
    local_forward_macs = int(res["totals"]["forward_macs"])
    rec["compute_matched"] = {"local_forward_macs": local_forward_macs}
    for label, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
        per_sample = DENSE_MACS_PER_SAMPLE[label]
        n_budget = max(1, int(local_forward_macs // per_sample))
        batch, lr = dense_cfg[label]
        m = train_torch_model(Xtr[:n_budget], Ytr[:n_budget], Xte, Yte, hidden=hidden,
                              epochs=1, lr=lr, batch_size=batch, seed=seed, metric="topk")
        m["samples_budget"] = int(n_budget)
        m["estimated_train_macs"] = int(n_budget * per_sample)
        m["per_sample_train_macs"] = int(per_sample)
        rec["compute_matched"][label] = m

    # Wall-time-matched: give each dense model the largest training prefix whose
    # measured one-pass training wall time scales to fit inside the local wall time.
    local_wall = float(res["totals"]["wall_seconds"])
    rec["wall_matched"] = {"local_wall_seconds": local_wall}
    for label, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
        batch, lr = dense_cfg[label]
        dense_wall = float(rec["dense_one_pass"][label]["wall_seconds"])
        n_wall = max(1, min(len(Xtr), int(round(len(Xtr) * local_wall / max(dense_wall, 1e-9)))))
        m = train_torch_model(Xtr[:n_wall], Ytr[:n_wall], Xte, Yte, hidden=hidden,
                              epochs=1, lr=lr, batch_size=batch, seed=seed, metric="topk")
        m["samples_budget"] = int(n_wall)
        m["target_wall_seconds"] = local_wall
        m["dense_full_pass_wall_seconds"] = dense_wall
        rec["wall_matched"][label] = m
    return rec


def main() -> None:
    bundle = load_eventized_digits()

    # Dev selection on seeds 0-2.
    dev_local: dict[str, list] = {}
    dense_grid = [(lr, batch) for lr in DENSE_LRS for batch in DENSE_BATCHES]
    dev_dense = {"linear_adam": {f"lr={lr},batch={batch}": [] for lr, batch in dense_grid},
                 "mlp64_adam": {f"lr={lr},batch={batch}": [] for lr, batch in dense_grid}}
    dev_records = []
    for seed in DEV_SEEDS:
        rec = summarize_seed(seed, bundle)
        dev_records.append(rec)
        for key, val in rec["local"].items():
            dev_local.setdefault(key, []).append(val["test"]["f1"])
        Xtr, Ytr, Xte, Yte, _, _ = make_data(seed, bundle)
        for label, hidden in [("linear_adam", None), ("mlp64_adam", 64)]:
            for lr, batch in dense_grid:
                m = train_torch_model(Xtr, Ytr, Xte, Yte, hidden=hidden, epochs=1,
                                      lr=lr, batch_size=batch, seed=seed, metric="topk")
                dev_dense[label][f"lr={lr},batch={batch}"].append(m["f1"])

    dev_local_summary = {k: {"mean_f1": float(np.mean(v)), "sd_f1": float(np.std(v, ddof=1))}
                         for k, v in dev_local.items()}
    best_local_key = max(dev_local_summary, key=lambda k: dev_local_summary[k]["mean_f1"])
    best_local = next(v for v in dev_records[0]["local"].values()
                      if f"eta={v['eta']},theta={v['theta']}" == best_local_key)
    local_cfg = (float(best_local["eta"]), float(best_local["theta"]))
    dense_cfg = {}
    dense_selection = {}
    dev_dense_summary = {}
    for label in dev_dense:
        dev_dense_summary[label] = {}
        for key, vals in dev_dense[label].items():
            dev_dense_summary[label][key] = {
                "mean_f1": float(np.mean(vals)), "sd_f1": float(np.std(vals, ddof=1))}
        best_key = max(dev_dense_summary[label],
                       key=lambda k: dev_dense_summary[label][k]["mean_f1"])
        parts = dict(p.split("=") for p in best_key.split(","))
        dense_cfg[label] = (int(parts["batch"]), float(parts["lr"]))
        dense_selection[label] = {"batch": dense_cfg[label][0], "lr": dense_cfg[label][1]}

    selection = {"local": {"eta": local_cfg[0], "theta": local_cfg[1]},
                 "dense": dense_selection}
    print("selection", selection, flush=True)

    # Held-out evaluation on seeds 601-605.
    records = []
    for seed in HELDOUT_SEEDS:
        rec = summarize_seed(seed, bundle, local_cfg=local_cfg, dense_cfg=dense_cfg)
        records.append(rec)
        l = rec["local"]["test"]
        dl = rec["dense_one_pass"]["linear_adam"]
        dm = rec["dense_one_pass"]["mlp64_adam"]
        cm = rec["compute_matched"]["mlp64_adam"]
        wm = rec["wall_matched"]["mlp64_adam"]
        print(f"seed {seed}: local F1={l['f1']:.4f} PA={l['pattern_acc']:.4f} "
              f"BCE={l['bce']:.4f} wall={rec['local']['train']['wall_seconds']:.3f} | "
              f"lin F1={dl['f1']:.4f}/PA={dl['pattern_acc']:.4f} | "
              f"mlp F1={dm['f1']:.4f}/PA={dm['pattern_acc']:.4f} | "
              f"cmCM F1={cm['f1']:.4f} | wmMLP n={wm['samples_budget']} "
              f"F1={wm['f1']:.4f} wall={wm['wall_seconds']:.3f}",
              flush=True)

    payload = {
        "experiment": "E6_natural_eventized_digits",
        "config": {
            "dataset": "sklearn.datasets.load_digits (UCI handwritten digits, 8x8, 1797 images)",
            "eventization": f"top-{S_IN} pixel intensities per image set to 1 in 128 dims (first 64 pixels, rest 0)",
            "target": f"fixed random {S_OUT}-of-{D} sparse class code per digit (code seed {CLASS_CODE_SEED})",
            "D": D, "test_fraction": TEST_FRACTION,
            "dev_seeds": DEV_SEEDS, "heldout_seeds": HELDOUT_SEEDS,
            "local_etas": LOCAL_ETAS, "local_thetas": LOCAL_THETAS,
            "dense_lrs": DENSE_LRS, "dense_batches": DENSE_BATCHES,
            "protocol_note": "v3 (final): dev seeds 0-2 select local eta/theta and dense batch/lr; fresh held-out seeds 601-605. v1 (fixed dense batch=256, seeds 401-405) and v2 (batch/lr tuned but epoch-checkpoint wall matching that did not fit a full epoch, seeds 501-505) are preserved separately. v3 defines wall-matched dense training as the largest training prefix fitting the local wall time.",
        },
        "dev_selection_summary": {"local": dev_local_summary, "dense": dev_dense_summary},
        "selection": selection,
        "records": records,
    }
    out = ROOT / "results" / "e6_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
