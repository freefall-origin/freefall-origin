"""Fast smoke tests for the PG-PAN minimal prototype."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freefall_origin.generator import (
    StreamConfig,
    generate_drift_stream,
    generate_stream,
    make_patterns,
    random_cycle_mapping,
)
from freefall_origin.metrics import binary_metrics, evaluate_binary_bits
from freefall_origin.pgpan import evaluate_params, run_local_delta
from freefall_origin.resources import (
    RESOURCE_AXES,
    ResourceMonitor,
    build_resource_vector,
    compare_resource_vectors,
    evaluate_resource_gate,
)


def tiny_data():
    patterns = make_patterns(K=8, D=64, s=8, seed=1)
    nxt = random_cycle_mapping(K=8, seed=2)
    cfg = StreamConfig(n_steps=4000, p_drop=0.16, p_add=0.024, p_jump=0.0, seed=3)
    return generate_stream(patterns, nxt, cfg)


def test_generator_shapes_and_sparsity():
    d = tiny_data()
    assert d["X"].shape == (4000, 64)
    assert d["Y"].shape == (4000, 64)
    assert np.all(d["Y"].sum(axis=1) == 8)
    assert 2.0 < d["X"].sum(axis=1).mean() < 16.0


def test_local_learning_improves_over_time():
    d = tiny_data()
    res = run_local_delta(d["X"][:3000], d["Y"][:3000], D=64, eta=0.05, theta=0.05, block_size=500)
    first, last = res["blocks"][0], res["blocks"][-1]
    assert last["f1"] >= first["f1"]
    assert last["f1"] > 0.95
    ev = evaluate_params(d["X"][3000:], d["Y"][3000:], res["W"], res["b"])
    assert ev["f1"] > 0.98
    assert np.isfinite(ev["bce"])


def test_gate_reduces_writes_without_collapsing_accuracy():
    d = tiny_data()
    r0 = run_local_delta(d["X"][:3000], d["Y"][:3000], D=64, eta=0.05, theta=0.0)
    r5 = run_local_delta(d["X"][:3000], d["Y"][:3000], D=64, eta=0.05, theta=0.05)
    e0 = evaluate_params(d["X"][3000:], d["Y"][3000:], r0["W"], r0["b"])["f1"]
    e5 = evaluate_params(d["X"][3000:], d["Y"][3000:], r5["W"], r5["b"])["f1"]
    assert r5["totals"]["edge_updates"] < r0["totals"]["edge_updates"] * 0.5
    assert abs(e5 - e0) < 0.05


def test_resource_monitor_and_vector_construction():
    with ResourceMonitor(sample_interval=0.005) as mon:
        total = sum(i * i for i in range(100_000))
    assert total > 0
    measured = mon.as_dict()
    assert measured["wall_seconds"] > 0.0
    assert measured["cpu_seconds"] >= 0.0
    assert "peak_sampled_rss_bytes" in measured
    assert "process_peak_working_set_bytes" in measured
    assert measured["sampling_method"] in {"psutil_thread", "unavailable"}

    train = {
        "wall_seconds": 1.2, "cpu_seconds": 1.1, "peak_sampled_rss_bytes": 1000,
        "rss_delta_bytes": 500, "process_peak_working_set_bytes": 2000,
    }
    inference = {"wall_seconds": 0.5, "cpu_seconds": 0.4, "peak_sampled_rss_bytes": 1200}
    vec = build_resource_vector(
        training_measured=train,
        inference_measured=inference,
        inference_samples=10,
        logical={
            "logical_forward_macs": 10_000,
            "logical_update_writes": 250,
            "parameters": 123,
            "model_bytes": 492,
            "training_examples": 50,
            "training_data_bytes": 3200,
        },
        environment={"platform": "test"},
    )
    assert np.isclose(vec["inference_wall_seconds_per_sample"], 0.05)
    assert np.isclose(vec["inference_cpu_seconds_per_sample"], 0.04)
    assert vec["parameters"] == 123 and vec["model_bytes"] == 492
    assert vec["training_peak_rss_bytes"] == 1000
    assert vec["training_energy_joules"] is None
    assert "training_energy_joules" in vec["unmeasured_reasons"]
    assert vec["environment"] == {"platform": "test"}


def _full_resource_vector(value=100.0, **overrides):
    vec = {axis: float(value) for axis in RESOURCE_AXES}
    vec.update(overrides)
    vec["unmeasured_reasons"] = {}
    return vec


def test_resource_gate_requires_capability_and_all_axes():
    baseline = _full_resource_vector(100.0)
    candidate = _full_resource_vector(20.0)
    comparisons = compare_resource_vectors(baseline, candidate)
    assert all(np.isclose(r["ratio"], 0.2) for r in comparisons.values())
    report = evaluate_resource_gate(baseline, candidate, capability_ok=True)
    assert report["status"] == "pass"
    assert report["failed_axes"] == [] and report["unmeasured_axes"] == []

    assert evaluate_resource_gate(baseline, candidate, capability_ok=False)["status"] == "fail"

    too_high = _full_resource_vector(20.0, training_wall_seconds=21.0)
    report_high = evaluate_resource_gate(baseline, too_high, capability_ok=True)
    assert report_high["status"] == "fail"
    assert "training_wall_seconds" in report_high["failed_axes"]

    missing = _full_resource_vector(20.0, training_energy_joules=None)
    report_missing = evaluate_resource_gate(baseline, missing, capability_ok=True)
    assert report_missing["status"] == "incomplete"
    assert "training_energy_joules" in report_missing["unmeasured_axes"]


def test_rvsee_packed_codebook_retrieval():
    from freefall_origin.rvsee import make_rvsee_task, rvsee_predict, pack_codebook
    task = make_rvsee_task(0, n_train=16, n_test=16)
    rp, fp = pack_codebook(task["role_bits"], task["filler_bits"])
    assert rp.nbytes + fp.nbytes == 1152
    pred, dist = rvsee_predict(task["test_bundles_packed"], task["test_query_roles"], rp, fp)
    assert pred.shape == (16,) and dist.shape == (16, 12)
    assert (pred == task["yte"]).mean() >= 0.9


def test_prec_reservoir_and_readout_shapes():
    from freefall_origin.prec import make_prec_task, fit_prec, predict_prec
    task = make_prec_task(0, n_train=32, n_test=8)
    assert task["train"]["Xflat"].shape == (32, 260)
    model, counts = fit_prec(task, {"alpha": 0.3, "eta": 0.08, "theta": 0.05}, 0)
    z = predict_prec(model, task["test"]["events"], task["test"]["query"])
    assert z.shape == (8, 64) and np.isfinite(z).all()
    assert model["W_out"].shape == (64, 133)
    assert counts["readout_forward_macs"] == 32 * 64 * 133


def test_rhem_exact_recall_and_model_bytes():
    from freefall_origin.prec import make_prec_task
    from freefall_origin.rhem import fit_rhem, predict_rhem, rhem_resource_counts
    task = make_prec_task(0, n_train=32, n_test=16)
    model = fit_rhem(task, 0)
    z = predict_rhem(model, task["test"]["events"], task["test"]["query"])
    assert z.shape == (16, 64)
    m = binary_metrics(z, task["test"]["Y"])
    assert m["f1"] > 0.999 and m["pattern_acc"] == 1.0
    rc = rhem_resource_counts(model, task)
    assert rc["parameters"] == 3072 and rc["model_bytes"] == 12288
    assert rc["training_examples"] == 0 and rc["training_data_bytes"] == 0


def test_rhem2_field_recall_equivalence_and_bytes():
    from freefall_origin.rhem2 import (make_prec2_task, fit_rhem2, rhem2_field_scores,
                                        predict_rhem2, rhem2_resource_counts)
    task = make_prec2_task(30, C=12, D=64, S=4, T=4, n_events=4, n_train=32, n_test=16)
    model = fit_rhem2(task, 30)
    z = predict_rhem2(model, task["test"]["events"], task["test"]["query"])
    m = binary_metrics(z, task["test"]["Y"])
    assert z.shape == (16, 64) and m["f1"] > 0.999 and m["pattern_acc"] == 1.0
    rc = rhem2_resource_counts(model, task)
    assert rc["parameters"] == 1792 and rc["model_bytes"] == 7168
    assert rc["training_examples"] == 0 and rc["training_data_bytes"] == 0
    W, Cc = model["W"], model["C"]
    K = np.einsum("tqj,sj,cj->tqsc", W, Cc, Cc, optimize=True)
    scores = rhem2_field_scores(model, task["test"]["events"], task["test"]["query"])
    clean = task["test"]["clean_events"]
    ev_syms = np.einsum("ntd,sd->nts", clean, Cc).argmax(axis=2)
    ref = np.zeros_like(scores)
    for i in range(len(clean)):
        q = int(task["test"]["query"][i].argmax())
        for t in range(clean.shape[1]):
            if clean[i, t].sum() > 0:
                ref[i] += K[t, q, ev_syms[i, t], :]
    assert np.allclose(scores, ref, atol=1e-3)


def test_rhem2_noise_and_irregular_slots():
    from freefall_origin.rhem2 import make_prec2_task, fit_rhem2, predict_rhem2
    task = make_prec2_task(30, C=12, D=64, S=4, T=8, n_events=4,
                           noise={"mode": "erase", "p": 0.25}, n_train=32, n_test=16)
    model = fit_rhem2(task, 30)
    z = predict_rhem2(model, task["test"]["events"], task["test"]["query"])
    assert z.shape == (16, 64) and np.isfinite(z).all()
    assert binary_metrics(z, task["test"]["Y"])["f1"] > 0.8


def test_metric_perfect_prediction():
    y = np.zeros((2, 5), dtype=np.float32)
    y[0, [0, 2]] = 1
    y[1, [1, 3]] = 1
    m = binary_metrics(y.copy(), y, k=2)
    assert np.isclose(m["f1"], 1.0) and m["pattern_acc"] == 1.0


def test_drift_generator_and_binary_bit_metrics():
    patterns = make_patterns(K=8, D=32, s=4, seed=7)
    a = random_cycle_mapping(K=8, seed=8)
    b = random_cycle_mapping(K=8, seed=9)
    d = generate_drift_stream(patterns, a, b, n_steps=200, ramp_start=50, ramp_end=150,
                              p_drop=0.1, p_add=0.01, p_jump=0.1, seed=10)
    assert d["X"].shape == (200, 32) and d["Y"].shape == (200, 32)
    assert np.all(d["alpha"][:50] == 0.0) and np.all(d["alpha"][150:] == 1.0)
    assert np.all(d["Y"].sum(axis=1) == 4)
    m = evaluate_binary_bits(np.array([[8.0, -8.0], [8.0, -8.0]], dtype=np.float32),
                             np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32))
    assert np.isclose(m["bit_accuracy"], 1.0) and m["exact_pattern"] == 1.0 and m["bce"] < 0.001


def test_ruleworld_splits_and_equivariance():
    from freefall_origin import ruleworld as rw
    assert len(rw.TRAIN_PROGRAMS) == 24 and len(rw.SAME_PARITY_PAIRS) == 18
    assert len(rw.MIXED_PARITY_PAIRS) == 18
    rng = np.random.default_rng(123)
    x = rng.integers(0, 4, size=(16, 4))
    rho = np.array([2, 0, 3, 1])
    for p in [(4,), (4, 5), (1, 4, 2)]:
        lhs = rho[rw.execute_program(p, x)]
        rhs = rw.execute_program(p, rho[x])
        assert np.array_equal(lhs, rhs)
    assert len(rw.train_permutations()) == 10
    t = rw.make_exec_train(40)
    assert t["X"].shape == (1536, 4) and t["programs"].shape == (1536, 5)
    assert rw.make_exec_split("unseen_pairs", 40)["X"].shape == (576, 4)
    assert rw.make_exec_split("triples", 40)["X"].shape == (576, 4)
    assert rw.make_exec_split("length5", 40)["X"].shape == (384, 4)
    assert rw.make_exec_split("renamed_unseen_pairs", 40)["X"].shape == (576, 4)
    assert len(rw.make_gen_train(40)["X"]) == 576
    assert len(rw.make_gen_unseen(40)["X"]) == 336
    assert len(rw.make_gen_renamed(40)["X"]) == 336
    assert rw.raw_data_bytes(t) == rw.raw_data_bytes(rw.make_exec_train(40))


def test_gcpc_units_composition_and_ablations():
    from freefall_origin import gcpc, ruleworld as rw
    t = rw.make_exec_train(40)
    units, fit = gcpc.fit_units_from_task(t)
    assert [u["split"] for u in units] == [None, None, None, None, (0, 3), (0, 1)]
    assert fit["stored_entries"] == 36 and fit["singles_used"] == 384
    for name in rw.EXEC_SPLIT_NAMES:
        split = rw.make_exec_split(name, 40)
        pred = gcpc.predict_exec(units, split)
        assert gcpc.exec_accuracy(pred, split["Y"]) == 1.0
    abl = gcpc.run_ablations(
        units, t, rw.make_exec_split("unseen_pairs", 40), rw.make_exec_split("triples", 40)
    )
    assert abl["all_gates_pass"]
    c = gcpc.exec_resource_counts(units, fit, t)
    assert c["logical_forward_macs"] == 0.0 and c["parameters"] == 36 and c["model_bytes"] == 36
    assert c["training_examples"] == 1536 and c["training_data_bytes"] == rw.raw_data_bytes(t)


def test_gcpc_generation_library_and_novelty():
    from freefall_origin import gcpc, ruleworld as rw
    gen_train = rw.make_gen_train(40)
    model, counts = gcpc.fit_gcpc_gen(gen_train)
    assert counts["library_size"] == 24 and counts["programs_enumerated"] == 9330
    shortest = gcpc.oracle_shortest_programs()
    assert len(shortest) == 24
    for name in ("gen_unseen", "gen_renamed"):
        task = rw.make_gen_unseen(40) if name == "gen_unseen" else rw.make_gen_renamed(40)
        progs = gcpc.predict_gcpc_gen(model, task["X"], task["Y"])
        met = gcpc.eval_generation(progs, task["X"], task["Y"], shortest)
        assert met["validity_rate"] == 1.0 and met["novelty_rate"] == 1.0
        assert met["exact_shortest_rate"] == 1.0
        assert met["mean_generated_length"] <= 5.0
    rc = gcpc.gen_resource_counts(counts, gen_train)
    assert rc["parameters"] == counts["parameters"] == 168
    assert rc["logical_forward_macs"] == 0.0 and rc["training_examples"] == 576


def test_h13_baseline_shapes_tiny():
    from freefall_origin import gcpc, ruleworld as rw
    from freefall_origin import h13_baselines as hb
    t = rw.make_exec_train(40)
    model, info = hb.fit_exec_baseline("dense_mlp", t, {"hidden": 32, "lr": 0.003, "epochs": 1}, 40)
    logits = hb.predict_exec_logits("dense_mlp", model, rw.make_exec_split("seen_primitives", 40))
    assert logits.shape == (192, 4, 4) and np.isfinite(logits).all()
    assert info["params"] > 0 and info["steps"] == 24
    lk = hb.ExecLookupExact().fit(t)
    pred = lk.predict(rw.make_exec_split("unseen_pairs", 40))
    assert pred.shape == (576, 4)
    gen_train = rw.make_gen_train(40)
    gm, gi = hb.fit_gen_baseline("gen_mlp", gen_train, {"hidden": 32, "lr": 0.003, "epochs": 1}, 40)
    task = rw.make_gen_unseen(40)
    progs = hb.predict_gen_programs("gen_mlp", gm, task)
    assert len(progs) == 336 and all(len(p) <= 5 for p in progs)
    shortest = gcpc.oracle_shortest_programs()
    assert np.isfinite(hb.gen_reference_ce("gen_mlp", gm, task, shortest))
    gl = hb.GenLookup().fit(gen_train)
    assert len(gl.predict(task)) == 336


def test_h14_causalworld_shapes_and_oracle():
    import math
    from freefall_origin import causalworld as cw
    assert cw.SEEDS_DEV == [50, 51, 52]
    assert cw.SEEDS_HELD == [741, 742, 743, 744, 745]
    assert len(cw.ALL_SPLIT_NAMES) == 8
    tr = cw.make_train(50)
    assert tr["samples"].shape == (48, 4000, 5)
    assert tr["queries"]["n_queries"] == 480
    assert np.max(np.abs(tr["queries"]["targets"].sum(axis=1) - 1.0)) < 1e-9
    sizes = {
        "seen_graphs": 480, "unseen_graphs": 320, "deep_chains": 320,
        "unseen_queries": 640, "confounded": 320, "renamed_unseen": 320,
        "gen_unseen": 320, "gen_renamed": 320,
    }
    for name, size in sizes.items():
        te = cw.make_eval_split(name, 50, train_task=tr)
        assert te["n_queries"] == size, (name, te["n_queries"])
        assert te["targets"].shape == (size, 32)
        assert np.max(np.abs(te["targets"].sum(axis=1) - 1.0)) < 1e-9
        active = (te["interventions"] >= 0).sum(axis=1)
        if name == "unseen_queries":
            assert np.all(active == 2)
        elif name not in ("seen_graphs",):
            assert np.all(active == 1)
    assert cw.feature_flat(tr["queries"]).shape == (480, 75)
    assert cw.feature_seq(tr["queries"]).shape == (480, 6, 13)
    assert math.ceil(480 / 256) == 2


def test_h14_lcc_fit_predict_and_ablations():
    from freefall_origin import causalworld as cw, lcc
    tr = cw.make_train(50)
    model, info = lcc.fit_lcc(tr)
    assert info["parameters"] == 22 and info["model_bytes"] == 176
    assert info["training_examples"] == 192000
    assert info["logical_update_writes"] == 960022
    rc = lcc.resource_counts(model)
    assert rc["logical_forward_macs"] == 0 and rc["model_bytes"] == 176
    for name in cw.EXEC_SPLIT_NAMES:
        te = cw.make_eval_split(name, 50, train_task=tr)
        pred = lcc.predict_lcc(model, te)
        met = lcc.dist_metrics(pred, te["targets"])
        assert pred.shape == (te["n_queries"], 32)
        assert np.allclose(pred.sum(axis=1), 1.0, atol=1e-9)
        assert met["dist_acc"] >= 0.95, (name, met)
    ug = cw.make_eval_split("unseen_graphs", 50, train_task=tr)
    cf = cw.make_eval_split("confounded", 50, train_task=tr)
    unit = lcc.unit_deletion_ablation(model, ug)
    assert unit["mean_drop"] >= 0.20 and unit["n_types_drop_ge_0.10"] >= 5
    comp = lcc.composition_off_ablation(model, ug)
    assert comp["dist_acc_drop"] >= 0.30
    cond = lcc.conditioning_ablation(model, cf)
    assert cond["mean_tv_increase"] >= 0.05 and cond["dist_acc_drop"] >= 0.10
    gen = cw.make_eval_split("gen_unseen", 50, train_task=tr)
    q = lcc.predict_lcc(model, gen)
    assert lcc.validity_rate(q, gen["targets"], 50) >= 0.80


def test_h14_baselines_fit_and_predict_smoke():
    import math
    from freefall_origin import causalworld as cw, lcc, h14_baselines as hb
    tr = cw.make_train(50)
    te = cw.make_eval_split("seen_graphs", 50, train_task=tr)
    steps_per_epoch = math.ceil(len(tr["queries"]["types"]) / hb.DENSE_BATCH)
    cfgs = {
        "dense_mlp": {"hidden": 32, "lr": 0.003, "epochs": 2},
        "dense_gru": {"hidden": 32, "lr": 0.003, "epochs": 2},
        "tiny_transformer": {"d_model": 32, "lr": 0.003, "epochs": 2},
    }
    for kind, cfg in cfgs.items():
        model, info = hb.fit_baseline(kind, tr, cfg, 50)
        pred = hb.predict_baseline(kind, model, te)
        assert pred.shape == (480, 32)
        assert np.allclose(pred.sum(axis=1), 1.0, atol=1e-6)
        assert info["params"] > 0 and info["steps"] == 2 * steps_per_epoch
        counts = hb.logical_counts(kind, info, tr, te)
        assert counts["logical_forward_macs"] > 0
        assert counts["logical_update_writes"] == info["steps"] * info["params"] * 3
    for kind in hb.MEMORIZERS:
        model, info = hb.fit_baseline(kind, tr, {}, 50)
        pred = hb.predict_baseline(kind, model, te)
        assert pred.shape == (480, 32)
        if kind == "lookup_exact":
            assert lcc.dist_metrics(pred, te["targets"])["dist_acc"] == 1.0
        counts = hb.logical_counts(kind, info, tr, te)
        assert counts["logical_forward_macs"] == 0


def test_fcll_tasks_and_oracle():
    from freefall_origin import fcll
    assert fcll.SEEDS_DEV == [60, 61, 62]
    assert fcll.SEEDS_HELD_RESERVED == [761, 762, 763, 764, 765]
    word = ["a", "b", "c"]
    expected = {0: "cba", 1: "bca", 2: "cab", 3: "bac", 4: "acb"}
    outs = {"".join(fcll.apply_rule(r, word)) for r in expected}
    assert len(outs) == 5
    for rid, target in expected.items():
        assert "".join(fcll.apply_rule(rid, word)) == target

    g_tr = fcll.make_greeting_data(60, "train")
    g_ev = fcll.make_greeting_data(60, "eval")
    assert g_tr["src"].shape == (12, 2) and g_tr["tgt"].shape == (12, 2)
    assert g_ev["n_examples"] == 4 and g_tr["sanity_only"] is True
    assert all(t == ["hi"] for t in g_tr["tgt_tokens"] + g_ev["tgt_tokens"])

    r_tr = fcll.make_rule_induction_data(60, "train", n_episodes=16, k_demos=3)
    r_ev = fcll.make_rule_induction_data(60, "eval", n_episodes=16, k_demos=3)
    r_held = fcll.make_rule_induction_data(60, fcll.HELD_RULE_SPLIT, n_episodes=16, k_demos=3)
    assert r_tr["src"].shape == (16, 28) and r_tr["tgt"].shape == (16, 4)
    assert set(r_tr["rule_ids"].tolist()) <= set(fcll.TRAIN_RULE_IDS)
    assert set(r_ev["rule_ids"].tolist()) <= set(fcll.TRAIN_RULE_IDS)
    assert set(r_held["rule_ids"].tolist()) == {fcll.HELD_RULE_ID}
    assert r_tr["k_demos"] == 3 and r_tr["n_rules"] == 5
    again = fcll.make_rule_induction_data(60, "train", n_episodes=16, k_demos=3)
    assert np.array_equal(r_tr["src"], again["src"]) and np.array_equal(r_tr["tgt"], again["tgt"])
    assert not np.array_equal(r_tr["src"], r_ev["src"])

    expr = ("then", ("reverse", ("repeat", "2", "hi")), ("then", "yo", "bye"))
    assert fcll.eval_command_expr(expr) == ["hi", "hi", "yo", "bye"]
    assert fcll.serialize_command_expr(expr) == [
        "then", "reverse", "repeat", "2", "hi", "then", "yo", "bye"]

    c_tr = fcll.make_command_data(60, "train", n_examples=32, depths=(0, 1, 2))
    c_un = fcll.make_command_data(60, "unseen_depth", n_examples=16, depths=(3, 4))
    c_ren = fcll.make_command_data(
        60, "renamed_words", n_examples=16, depths=(0, 1, 2), renamed=True)
    assert set(c_un["depths"]) <= {3, 4} and c_ren["renamed"] is True
    assert c_tr["src"].shape[0] == 32 and c_un["src"].shape[0] == 16
    summ = fcll.data_summary(c_tr)
    assert summ["task"] == "compositional_commands" and "depth_counts" in summ
    assert summ["vocab_size"] == len(fcll.SPECIAL_TOKENS) + len(fcll.COMMAND_TOKENS)


def test_fcll_baselines_smoke():
    from freefall_origin import fcll, fcll_baselines as fb
    tr = fcll.make_rule_induction_data(60, "train", n_episodes=8, k_demos=2)
    ev = {
        "eval": fcll.make_rule_induction_data(60, "eval", n_episodes=4, k_demos=2),
        fcll.HELD_RULE_SPLIT: fcll.make_rule_induction_data(
            60, fcll.HELD_RULE_SPLIT, n_episodes=4, k_demos=2),
    }
    cfg = {
        "epochs": 1, "batch_size": 8, "lr": 0.003, "d_model": 16, "nhead": 2,
        "ff": 32, "layers": 1, "hidden": 32, "max_len": 64, "threads": 1,
    }
    for kind in fb.MODEL_KINDS:
        _, info = fb.train_fcll_model(kind, tr, ev, cfg, 60)
        assert info["params"] > 0 and info["model_bytes"] == 4 * info["params"]
        assert info["steps"] == 1 and len(info["history"]) == 2
        assert info["examples_seen"] == info["steps"] * info["batch_size"]
        assert info["logical_update_writes"] == info["steps"] * info["params"] * 3
        assert np.isfinite(info["final_train_loss"])
        for split in ev:
            met = info["final_eval"][split]
            assert 0.0 <= met["exact_acc"] <= 1.0 and 0.0 <= met["token_acc"] <= 1.0
            assert np.isfinite(met["loss"])
        assert fb.steps_to_threshold(info["history"], "eval", 0.0) == 0
        assert fb.steps_to_threshold(info["history"], "eval", 2.0) is None


def test_fcll_diagnostics_probe_and_unit_ablation():
    from freefall_origin import fcll, fcll_baselines as fb
    tr = fcll.make_rule_induction_data(60, "train", n_episodes=16, k_demos=2)
    ev = {
        "eval": fcll.make_rule_induction_data(60, "eval", n_episodes=8, k_demos=2),
        fcll.HELD_RULE_SPLIT: fcll.make_rule_induction_data(
            60, fcll.HELD_RULE_SPLIT, n_episodes=8, k_demos=2),
    }
    cfg = {
        "epochs": 2, "batch_size": 8, "lr": 0.01, "d_model": 8, "nhead": 2,
        "ff": 8, "layers": 1, "hidden": 8, "max_len": 64, "threads": 1,
    }
    for kind in fb.MODEL_KINDS:
        model, _ = fb.train_fcll_model(kind, tr, {"eval": ev["eval"]}, cfg, 60)
        base = fb.greedy_exact_accuracy(model, ev["eval"])
        full = fb.evaluate_model(model, ev["eval"])
        assert np.isclose(base, full["exact_acc"])
        xtr = fb.collect_encoder_representations(model, tr)
        xev = fb.collect_encoder_representations(model, ev["eval"])
        assert xtr.shape == (16, 8) and xev.shape == (8, 8)
        probe = fb.linear_probe_accuracy(xtr, tr["tgt"][:, 0], xev, ev["eval"]["tgt"][:, 0])
        assert probe["accuracy"] is None or 0.0 <= probe["accuracy"] <= 1.0
        assert 0.0 <= probe["coverage"] <= 1.0
        abl = fb.unit_deletion_ablation(model, ev["eval"], max_units=4)
        assert abl["n_units_tested"] == 4 and abl["layer_out_features"] == 8
        assert abl["unit_kind"] in {"mlp_hidden", "encoder_ff"}
        assert -1.0 <= abl["mean_drop"] <= 1.0 and 0.0 <= abl["max_drop"] <= 1.0
        assert fb.greedy_exact_accuracy(model, ev["eval"]) == base


def test_fcll_command_extrap_depth_data():
    from freefall_origin import fcll
    d = fcll.make_command_data(60, "extrap_depth", n_examples=16, depths=(5,))
    assert d["src"].shape[0] == 16 and set(d["depths"]) == {5}
    assert d["tgt"].shape[1] >= 2 and np.all((d["tgt"] == fcll.EOS).any(axis=1))
    again = fcll.make_command_data(60, "extrap_depth", n_examples=16, depths=(5,))
    assert np.array_equal(d["src"], again["src"]) and np.array_equal(d["tgt"], again["tgt"])


def test_fcll_stage2_scaling_runner_logic():
    import importlib.util
    from freefall_origin import fcll
    assert fcll.SEEDS_HELD_RESERVED_STAGE2 == [771, 772, 773, 774, 775]
    spec = importlib.util.spec_from_file_location(
        "run_fcll_stage2", ROOT / "experiments" / "run_fcll_stage2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.SEEDS_HELD == fcll.SEEDS_HELD_RESERVED_STAGE2
    assert {a: mod.arm_steps(a) for a in mod.ARMS} == {
        "base": 450, "data30_1ep": 450, "steps4": 1800, "data4": 1800, "data15": 1800}
    assert mod.ARMS["data30_1ep"]["n_examples"] == 14400
    assert mod.MILESTONES == [450, 1800]
    assert mod.outcome_for(0.85, 0.25, 0.55) == "supported"
    assert mod.outcome_for(0.50, 0.25, 0.30) == "partial"
    assert mod.outcome_for(0.90, 0.10, 0.60) == "not_supported"
    assert mod.outcome_for(0.85, 0.20, 0.50) == "supported"
