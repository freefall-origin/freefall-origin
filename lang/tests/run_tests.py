"""Pytest-free tests for FFL v0.1 (compile, shape checks, RHEM-F equivalence)."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

LANG = Path(__file__).resolve().parents[1]
REPO = LANG.parent
sys.path.insert(0, str(LANG / "src"))
sys.path.insert(0, str(REPO / "src"))

from fflang import CompileError, compile_file, compile_source, load_compiled  # noqa: E402
from freefall_origin.metrics import binary_metrics  # noqa: E402
from freefall_origin.rhem2 import fit_rhem2, make_prec2_task, predict_rhem2  # noqa: E402

EXAMPLE = LANG / "examples" / "rhem_f.ffl"


def test_rhem_example_compiles_and_matches_prototype():
    result = compile_file(EXAMPLE)
    mf = result.manifest
    assert mf["language"] == "ffl" and mf["version"] == "0.1.0"
    assert mf["parameters"] == 1792 and mf["model_bytes"] == 7168
    tables = {t["name"]: t for t in mf["tables"]}
    assert tables["codebook"]["role"] == "param" and tables["codebook"]["bytes"] == 3072
    assert tables["W"]["role"] == "model_table" and tables["W"]["bytes"] == 4096
    synth_ops = mf["functions"]["synth_W"]["ops"]
    assert synth_ops[0]["op"] == "phase_kernel" and synth_ops[0]["synthesis_cosines"] == 4096
    pred = mf["functions"]["predict"]
    assert pred["return"] == {"dtype": "f32", "shape": [400, 64]}
    assert pred["estimated_macs"] == 400 * 4 * 64 + 400 * 64 * 12
    mod = load_compiled(result, "ffl_rhem_generated")
    task = make_prec2_task(30, C=12, D=64, S=4, T=4, n_events=4)
    model = fit_rhem2(task, 30)
    w = mod.synth_W(9_180_000 + 30)
    assert np.array_equal(w, model["W"])
    z = mod.predict(task["test"]["events"], task["test"]["query"], w, task["codewords"])
    z_ref = predict_rhem2(model, task["test"]["events"], task["test"]["query"])
    assert z.shape == (400, 64)
    assert np.array_equal(z, z_ref)
    mm = binary_metrics(z, task["test"]["Y"])
    assert mm["f1"] > 0.999 and mm["pattern_acc"] == 1.0


def test_generated_source_is_standalone_python_without_annotations():
    result = compile_file(EXAMPLE)
    src = result.python_source
    assert "from fflang.runtime import" in src
    assert "f32[" not in src and "i64" not in src
    assert "def predict(events, query, W, codebook):" in src
    assert "def synth_W(seed):" in src


def test_cos_mean_elementwise_function_compiles_and_runs():
    src = """
shapes = {"B": 2, "T": 3, "D": 4}
x: f32[B, T, D]

def avg_cos(v: f32[B, T, D]) -> f32[T, D]:
    c = cos(v)
    return mean(c, axis=0)
"""
    res = compile_source(src, "avg_cos.ffl")
    assert res.manifest["functions"]["avg_cos"]["return"] == {"dtype": "f32", "shape": [3, 4]}
    assert res.manifest["model_bytes"] == 2 * 3 * 4 * 4
    mod = load_compiled(res, "ffl_avg_cos")
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10.0
    out = mod.avg_cos(x)
    assert out.shape == (3, 4) and np.allclose(out, np.mean(np.cos(x), axis=0), atol=1e-6)


def test_shape_errors_rejected():
    base = EXAMPLE.read_text(encoding="utf-8")
    bad = base.replace("matmul(field, transpose(codebook))", "matmul(field, codebook)")
    try:
        compile_source(bad, "bad_matmul.ffl")
    except CompileError as exc:
        assert "inner dimension mismatch" in str(exc)
    else:
        raise AssertionError("expected CompileError for matmul shape mismatch")
    bad2 = base.replace("-> f32[N, D]:\n    field", "-> f32[N, C]:\n    field")
    try:
        compile_source(bad2, "bad_return.ffl")
    except CompileError as exc:
        assert "return type mismatch" in str(exc)
    else:
        raise AssertionError("expected CompileError for return type mismatch")


def test_unsupported_constructs_rejected():
    for src, needle in [
        ("shapes = {'D': 4}\nW: f32[D]\ndef f(x: f32[D]) -> f32[D]:\n    for i in range(2):\n        x = x\n    return x\n", "straight-line"),
        ("shapes = {'D': 4}\nW: f32[D]\ndef f(x: f32[D]) -> f32[D]:\n    return einsum(x)\n", "unsupported function/builtin"),
        ("shapes = {'D': 4}\nparams = ['missing']\nW: f32[D]\ndef f(x: f32[D]) -> f32[D]:\n    return relu(x)\n", "no table declaration"),
        ("shapes = {'D': 4}\nW: f32[D]\ndef f(x: f32[D]) -> f32[D]:\n    return relu(x, x)\n", "too many arguments"),
    ]:
        try:
            compile_source(src, "bad.ffl")
        except CompileError as exc:
            assert needle in str(exc), (needle, str(exc))
        else:
            raise AssertionError(f"expected CompileError containing {needle!r}")


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} FFL tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
