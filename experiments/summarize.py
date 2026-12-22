"""Aggregate experiment JSON files, compute descriptive statistics, write tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def ms(values) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def paired(a, b) -> dict:
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    m, sd = ms(d)
    try:
        p = float(stats.ttest_rel(a, b).pvalue)
    except Exception:
        p = float("nan")
    return {"mean_difference": m, "sd_difference": sd, "paired_t_p_two_sided": p}


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def summarize_e1() -> tuple[dict, str]:
    p = json.loads((RES / "e1_results.json").read_text(encoding="utf-8"))
    recs = p["records"]; ths = p["config"]["thetas"]
    summary = {"config": p["config"], "models": {}}
    rows = []
    for th in ths:
        d = {}
        for metric in ["f1", "pattern_acc", "bce"]:
            m, s = ms([r["local"][str(th)]["test"][metric] for r in recs])
            d[metric] = {"mean": m, "sd": s}
        for metric in ["edge_updates", "forward_macs", "error_rows", "wall_seconds"]:
            m, s = ms([r["local"][str(th)]["train"][metric] for r in recs])
            d[metric] = {"mean": m, "sd": s}
        d["edge_reduction_vs_ungated_local"] = float(np.mean([
            r["local"]["0.0"]["train"]["edge_updates"] / r["local"][str(th)]["train"]["edge_updates"] for r in recs]))
        d["edge_reduction_vs_dense_equivalent"] = float(np.mean([
            r["local"][str(th)]["train"]["dense_edge_updates_eq"] / r["local"][str(th)]["train"]["edge_updates"] for r in recs]))
        d["forward_reduction_vs_dense"] = float(np.mean([
            r["local"][str(th)]["train"]["dense_forward_macs_eq"] / r["local"][str(th)]["train"]["forward_macs"] for r in recs]))
        summary["models"][f"local_theta_{th}"] = d
        rows.append([
            f"PG-PAN local, theta={th}", f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['pattern_acc']['mean']:.4f} ± {d['pattern_acc']['sd']:.4f}",
            f"{d['bce']['mean']:.4f} ± {d['bce']['sd']:.4f}",
            f"{d['edge_updates']['mean']/1e6:.2f}M",
            f"{d['edge_reduction_vs_ungated_local']:.2f}x",
            f"{d['wall_seconds']['mean']:.2f}",
        ])
    for key in ["linear_adam", "mlp64_adam"]:
        d = {}
        for metric in ["f1", "pattern_acc", "bce", "wall_seconds", "params", "samples_seen"]:
            m, s = ms([r["baselines"][key][metric] for r in recs])
            d[metric] = {"mean": m, "sd": s}
        summary["models"][key] = d
        rows.append([
            key + " (dense, backprop)", f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['pattern_acc']['mean']:.4f} ± {d['pattern_acc']['sd']:.4f}",
            f"{d['bce']['mean']:.4f} ± {d['bce']['sd']:.4f}",
            "dense", "dense", f"{d['wall_seconds']['mean']:.2f}",
        ])
    bayes = {}
    for metric in ["f1", "pattern_acc"]:
        m, s = ms([r["bayes"][metric] for r in recs]); bayes[metric] = {"mean": m, "sd": s}
    bayes["next_state_accuracy"] = ms([r["bayes"]["next_state_accuracy"] for r in recs])
    summary["bayes"] = bayes
    rows.append(["Bayes reference (known model)", f"{bayes['f1']['mean']:.4f} ± {bayes['f1']['sd']:.4f}",
                 f"{bayes['pattern_acc']['mean']:.4f} ± {bayes['pattern_acc']['sd']:.4f}",
                 "—", "—", "—", "—"])
    # paired comparisons at the primary operating point theta=0.05
    loc = [r["local"]["0.05"]["test"] for r in recs]
    mlp = [r["baselines"]["mlp64_adam"] for r in recs]
    lin = [r["baselines"]["linear_adam"] for r in recs]
    summary["paired_theta_0.05"] = {
        "vs_mlp_f1": paired([x["f1"] for x in loc], [x["f1"] for x in mlp]),
        "vs_mlp_pattern_acc": paired([x["pattern_acc"] for x in loc], [x["pattern_acc"] for x in mlp]),
        "vs_linear_f1": paired([x["f1"] for x in loc], [x["f1"] for x in lin]),
        "vs_linear_pattern_acc": paired([x["pattern_acc"] for x in loc], [x["pattern_acc"] for x in lin]),
    }
    active_mean = float(np.mean([r["local"]["0.0"]["train"]["active_bits"] / r["local"]["0.0"]["train"]["samples"] for r in recs]))
    dense_f = float(np.mean([r["local"]["0.0"]["train"]["dense_forward_macs_eq"] for r in recs]))
    sparse_f = float(np.mean([r["local"]["0.0"]["train"]["forward_macs"] for r in recs]))
    summary["ops"] = {"mean_active_bits": active_mean, "dense_forward_macs_eq_mean": dense_f,
                      "sparse_forward_macs_mean": sparse_f,
                      "forward_reduction": dense_f / sparse_f,
                      "params_local": 128 * 128 + 128, "params_linear": 128 * 128 + 128,
                      "params_mlp64": 16576}
    table = md_table(
        ["Model", "Test F1", "Test pattern acc.", "Test BCE", "Weight-edge updates (train)", "Write reduction vs ungated", "Train wall s"],
        rows)
    return summary, table


def summarize_e2() -> tuple[dict, str]:
    p = json.loads((RES / "e2_results.json").read_text(encoding="utf-8"))
    recs = p["records"]; ths = p["config"]["thetas"]
    summary = {"config": p["config"], "theta": {}}
    rows = []
    ungated_edges = {
        phase: np.mean([r["theta"]["0.0"]["summary"][phase + "_edge_updates_per_block"] for r in recs])
        for phase in ["pre", "post_late"]
    }
    for th in ths:
        ss = [r["theta"][str(th)]["summary"] for r in recs]
        d = {}
        for k in ["pre_f1_mean", "post_late_f1_mean", "pre_edge_updates_per_block",
                  "post_late_edge_updates_per_block", "post_late_error_rows_per_block",
                  "pre_mean_abs_error", "transient_peak_mean_abs_error",
                  "transient_peak_abs_error_over_pre"]:
            m, s = ms([x[k] for x in ss]); d[k] = {"mean": m, "sd": s}
        rm, rs = ms([x["recovery_step_90pct_pre_f1"] for x in ss])
        d["recovery_steps"] = {"mean": rm, "sd": rs}
        d["write_reduction_pre_vs_ungated"] = float(np.mean([
            r["theta"]["0.0"]["summary"]["pre_edge_updates_per_block"] / r["theta"][str(th)]["summary"]["pre_edge_updates_per_block"] for r in recs]))
        d["write_reduction_post_vs_ungated"] = float(np.mean([
            r["theta"]["0.0"]["summary"]["post_late_edge_updates_per_block"] / r["theta"][str(th)]["summary"]["post_late_edge_updates_per_block"] for r in recs]))
        pe_m, pe_s = ms([x["transient_peak_over_pre_edges"] for x in ss])
        d["peak_edge_updates_over_own_pre"] = {"mean": pe_m, "sd": pe_s}
        summary["theta"][str(th)] = d
        rows.append([
            str(th), f"{d['pre_f1_mean']['mean']:.4f} ± {d['pre_f1_mean']['sd']:.4f}",
            f"{d['post_late_f1_mean']['mean']:.4f} ± {d['post_late_f1_mean']['sd']:.4f}",
            f"{d['recovery_steps']['mean']:.0f}",
            f"{d['write_reduction_pre_vs_ungated']:.2f}x / {d['write_reduction_post_vs_ungated']:.2f}x",
            f"{d['transient_peak_abs_error_over_pre']['mean']:.2f}x",
        ])
    table = md_table(
        ["Gate theta", "Pre-switch F1", "Post-switch steady F1", "Steps to 90% pre F1",
         "Write reduction pre / post vs ungated", "Peak mean |error| / pre"],
        rows)
    return summary, table


def summarize_e3() -> tuple[dict, str]:
    p = json.loads((RES / "e3_results.json").read_text(encoding="utf-8"))
    recs = p["records"]; mults = p["config"]["multipliers"]; ths = p["config"]["thetas"]
    summary = {"config": p["config"], "conditions": {}}
    rows = []
    for m in mults:
        cond = {"f1": {}, "pattern_acc": {}}
        row = [str(m)]
        for th in ths:
            f1 = ms([r["conditions"][str(m)]["models"][str(th)]["f1"] for r in recs])
            pa = ms([r["conditions"][str(m)]["models"][str(th)]["pattern_acc"] for r in recs])
            cond["f1"][str(th)] = {"mean": f1[0], "sd": f1[1]}
            cond["pattern_acc"][str(th)] = {"mean": pa[0], "sd": pa[1]}
        cond["bayes"] = {k: {"mean": ms([r["conditions"][str(m)]["bayes"][k] for r in recs])[0]}
                         for k in ["f1", "pattern_acc"]}
        summary["conditions"][str(m)] = cond
        rows.append([str(m), f"{cond['f1']['0.0']['mean']:.4f}", f"{cond['f1']['0.05']['mean']:.4f}",
                     f"{cond['pattern_acc']['0.0']['mean']:.4f}", f"{cond['pattern_acc']['0.05']['mean']:.4f}",
                     f"{cond['pattern_acc']['0.1']['mean']:.4f}", f"{cond['bayes']['pattern_acc']['mean']:.4f}"])
    table = md_table(
        ["Corruption multiplier", "F1 theta=0", "F1 theta=0.05", "Pattern acc theta=0",
         "Pattern acc theta=0.05", "Pattern acc theta=0.10", "Bayes pattern acc"],
        rows)
    return summary, table


def summarize_e4() -> tuple[dict, str]:
    p = json.loads((RES / "e4_results.json").read_text(encoding="utf-8"))
    recs = p["records"]; cfg = p["config"]; sel = p["selection"]
    summary = {"config": cfg, "selection": sel, "models": {}, "paired": {}}
    rows = []

    def add_model(name, test_vals, train_vals, extra):
        d = {}
        for k in ["f1", "pattern_acc", "bce"]:
            m, s = ms(test_vals[k]); d[k] = {"mean": m, "sd": s}
        for k in ["edge_updates", "forward_macs", "error_rows", "wall_seconds"]:
            if train_vals is not None:
                m, s = ms(train_vals[k]); d[k] = {"mean": m, "sd": s}
        d.update(extra)
        summary["models"][name] = d
        return d

    local_specs = [
        ("local_selected_theta_0.0", "selected_theta_0.0", "theta=0"),
        ("local_selected_theta_0.05", "selected_theta_0.05", "theta=0.05"),
        ("local_primary_theta_0.05", "primary_theta_0.05", "primary theta=0.05, eta=0.05"),
    ]
    for name, key, label in local_specs:
        tests = [r["local"][key]["test"] for r in recs]
        trains = [r["local"][key]["train"] for r in recs]
        eta = float(np.mean([r["local"][key]["eta"] for r in recs]))
        d = add_model(
            name,
            {k: [x[k] for x in tests] for k in ["f1", "pattern_acc", "bce"]},
            {k: [x[k] for x in trains] for k in ["edge_updates", "forward_macs", "error_rows", "wall_seconds"]},
            {"eta": eta},
        )
        rows.append([
            f"PG-PAN local, {label}", f"eta={eta:g}",
            f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['pattern_acc']['mean']:.4f} ± {d['pattern_acc']['sd']:.4f}",
            f"{d['bce']['mean']:.4f} ± {d['bce']['sd']:.4f}",
            f"{d['edge_updates']['mean']/1e6:.2f}M",
            f"{d['wall_seconds']['mean']:.2f}",
        ])

    for key, label in [("linear_adam", "Dense linear, 1 pass, tuned"), ("mlp64_adam", "Dense MLP-64, 1 pass, tuned")]:
        tests = [r["dense_one_pass"][key] for r in recs]
        gets = {k: [x[k] for x in tests] for k in ["f1", "pattern_acc", "bce", "wall_seconds", "samples_seen"]}
        d = {}
        for k, vals in gets.items():
            m, s = ms(vals); d[k] = {"mean": m, "sd": s}
        d["lr"] = float(np.mean([x["lr"] for x in tests]))
        summary["models"][key + "_one_pass"] = d
        rows.append([
            f"{label} (lr={d['lr']:g})", "1 epoch",
            f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['pattern_acc']['mean']:.4f} ± {d['pattern_acc']['sd']:.4f}",
            f"{d['bce']['mean']:.4f} ± {d['bce']['sd']:.4f}",
            "dense", f"{d['wall_seconds']['mean']:.2f}",
        ])

    for key, label in [("linear_adam", "Dense linear, 20 epochs, lr=2e-3"),
                       ("mlp64_adam", "Dense MLP-64, 20 epochs, lr=2e-3")]:
        tests = [r["dense_curves"][key] for r in recs]
        d = {}
        for k in ["f1", "pattern_acc", "bce", "wall_seconds", "params", "total_train_macs"]:
            m, s = ms([x[k] for x in tests]); d[k] = {"mean": m, "sd": s}
        d["curve_f1_by_epoch"] = {}
        for ep in [1, 5, 10, 15, 20]:
            m, s = ms([x["curve"][ep - 1]["f1"] for x in tests])
            d["curve_f1_by_epoch"][str(ep)] = {"mean": m, "sd": s}
        summary["models"][key + "_20ep_curve"] = d
        rows.append([
            label, "20 epochs",
            f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['pattern_acc']['mean']:.4f} ± {d['pattern_acc']['sd']:.4f}",
            f"{d['bce']['mean']:.2f}" if False else f"{d['bce']['mean']:.4f} ± {d['bce']['sd']:.4f}",
            "dense", f"{d['wall_seconds']['mean']:.2f}",
        ])

    l0 = [r["local"]["selected_theta_0.0"] for r in recs]
    l5 = [r["local"]["selected_theta_0.05"] for r in recs]
    lp5 = [r["local"]["primary_theta_0.05"] for r in recs]
    dlin = [r["dense_one_pass"]["linear_adam"] for r in recs]
    dmlp = [r["dense_one_pass"]["mlp64_adam"] for r in recs]
    summary["paired"]["selected_local_gated_vs_ungated"] = {
        "f1": paired([x["test"]["f1"] for x in l5], [x["test"]["f1"] for x in l0]),
        "pattern_acc": paired([x["test"]["pattern_acc"] for x in l5], [x["test"]["pattern_acc"] for x in l0]),
        "bce": paired([x["test"]["bce"] for x in l5], [x["test"]["bce"] for x in l0]),
        "write_reduction_vs_ungated": float(np.mean([
            a["train"]["edge_updates"] / b["train"]["edge_updates"] for a, b in zip(l0, l5)])),
    }
    summary["paired"]["selected_local_gated_vs_one_pass_linear"] = {
        "f1": paired([x["test"]["f1"] for x in l5], [x["f1"] for x in dlin]),
        "pattern_acc": paired([x["test"]["pattern_acc"] for x in l5], [x["pattern_acc"] for x in dlin]),
        "bce": paired([x["test"]["bce"] for x in l5], [x["bce"] for x in dlin]),
    }
    summary["paired"]["selected_local_gated_vs_one_pass_mlp"] = {
        "f1": paired([x["test"]["f1"] for x in l5], [x["f1"] for x in dmlp]),
        "pattern_acc": paired([x["test"]["pattern_acc"] for x in l5], [x["pattern_acc"] for x in dmlp]),
        "bce": paired([x["test"]["bce"] for x in l5], [x["bce"] for x in dmlp]),
    }

    # Compute-matched dense baselines.
    cm_summary = {"local_forward_macs": ms([r["compute_matched"]["local_forward_macs"] for r in recs])}
    cm_rows = []
    for key, label in [("linear_adam", "Dense linear, compute-matched"),
                       ("mlp64_adam", "Dense MLP-64, compute-matched")]:
        vals = [r["compute_matched"][key] for r in recs]
        d = {}
        for k in ["f1", "pattern_acc", "bce", "n_train_used", "estimated_train_macs", "wall_seconds_total"]:
            m, s = ms([x[k] for x in vals]); d[k] = {"mean": m, "sd": s}
        d["lr"] = float(np.mean([x["lr"] for x in vals]))
        cm_summary[key] = d
        cm_rows.append([
            f"{label} (lr={d['lr']:g})", f"{d['n_train_used']['mean']:.0f}",
            f"{d['estimated_train_macs']['mean']/1e6:.2f}M",
            f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['wall_seconds_total']['mean']:.2f}",
        ])
    summary["compute_matched"] = cm_summary

    # Wall-time-matched dense baselines.
    wm_summary = {}
    wm_rows = []
    for key, label in [("linear_adam", "Dense linear, wall-matched"),
                       ("mlp64_adam", "Dense MLP-64, wall-matched")]:
        vals = [r["wall_matched"][key] for r in recs]
        d = {}
        for k in ["matched_epoch", "matched_wall_seconds", "f1", "pattern_acc", "bce",
                  "full_curve_final_f1", "full_curve_total_wall_seconds"]:
            good = [x[k] for x in vals if x[k] is not None]
            m, s = ms(good) if good else (float("nan"), float("nan"))
            d[k] = {"mean": m, "sd": s}
        d["full_matched_count"] = int(sum(x["f1"] is not None for x in vals))
        wm_summary[key] = d
        wm_rows.append([
            label, f"{d['matched_epoch']['mean']:.1f}",
            f"{d['matched_wall_seconds']['mean']:.2f}",
            f"{d['f1']['mean']:.4f} ± {d['f1']['sd']:.4f}",
            f"{d['full_curve_final_f1']['mean']:.4f}",
        ])
    summary["wall_matched"] = {
        "local_wall_seconds": ms([r["wall_matched"]["local_wall_seconds"] for r in recs]),
        **wm_summary,
    }
    summary["paired"]["wall_matched_linear_vs_local_primary"] = paired(
        [r["wall_matched"]["linear_adam"]["f1"] for r in recs], [x["test"]["f1"] for x in lp5])
    summary["paired"]["wall_matched_mlp_vs_local_primary"] = paired(
        [r["wall_matched"]["mlp64_adam"]["f1"] for r in recs], [x["test"]["f1"] for x in lp5])

    table1 = md_table(
        ["Model", "Schedule", "Test F1", "Test pattern acc.", "Test BCE", "Weight-edge updates (train)", "Train wall s"],
        rows)
    table2 = md_table(
        ["Model", "Matched samples/epoch", "Matched training MACs", "Test F1", "Wall to matched point s"],
        [["PG-PAN local, primary theta=0.05", "25,000 (1 pass)",
          f"{cm_summary['local_forward_macs'][0]/1e6:.2f}M forward",
          f"{summary['models']['local_primary_theta_0.05']['f1']['mean']:.4f}",
          f"{summary['models']['local_primary_theta_0.05']['wall_seconds']['mean']:.2f}"]]
        + cm_rows
        + wm_rows)
    table_text = (
        "### E4 — One-pass baselines and fairness checks (n=5 held-out seeds)\n\n" + table1
        + "\n### E4 — Compute- and wall-time-matched comparisons\n\n" + table2
    )
    return summary, table_text


def main() -> None:
    e1, t1 = summarize_e1(); e2, t2 = summarize_e2(); e3, t3 = summarize_e3()
    e4, t4 = summarize_e4()
    summary = {"e1": e1, "e2": e2, "e3": e3, "e4": e4}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = (
        "# Result Tables (generated from JSON; do not edit by hand)\n\n"
        "All values are mean ± sample standard deviation over n=5 held-out seeds.\n\n"
        "## E1 — Sparse event-transition prediction (25k train, 5k test)\n\n" + t1 + "\n"
        "## E2 — Rule switch at step 15,000 (500-step blocks)\n\n" + t2 + "\n"
        "## E3 — Corruption generalization\n\n" + t3 + "\n"
        "## E4 — Fairness, one-pass baselines, and matched budgets\n\n" + t4
    )
    (RES / "tables.md").write_text(md, encoding="utf-8")
    print("wrote summary.json and tables.md")


if __name__ == "__main__":
    main()
