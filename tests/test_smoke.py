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
