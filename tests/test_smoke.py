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
