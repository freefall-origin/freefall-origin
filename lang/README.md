# FFL — FreeFall Language (v0.1 exploratory prototype)

**Status:** working prototype, 2026-12-23 · **License:** Apache-2.0 (code) / CC-BY-4.0 (docs)

FFL is a small statically typed array/kernel language for the FreeFall architecture path: phase-interference memory, linear field recall, and winner-take-all sparse spike readout are first-class builtins, and the compiler emits a static resource manifest alongside standalone Python/NumPy code. It is a **Stage 3 enabler** — a tool to express and account for mechanisms like H08 RHEM-F cleanly — not evidence that any architecture reaches the 80% resource target, and not a frontier/strong-AI result.

## Quick start

```powershell
python lang/ffl.py check lang/examples/rhem_f.ffl
python lang/ffl.py resources lang/examples/rhem_f.ffl
python lang/ffl.py compile lang/examples/rhem_f.ffl --out lang/build/rhem_f.py --manifest lang/build/rhem_f.json
python lang/tests/run_tests.py
```

The example compiles the Stage 2 RHEM-F memory:

```
shapes = {"B": 4, "T": 4, "C": 12, "D": 64, "N": 400}
params = ["codebook"]
codebook: f32[C, D]
W: f32[T, T, D]

def synth_W(seed: i64) -> f32[T, T, D]:
    return phase_kernel(seed, B, T, D)

def predict(events: f32[N, T, D], query: f32[N, T], W: f32[T, T, D], codebook: f32[C, D]) -> f32[N, D]:
    field = field_recall(W, events, query)
    scores = matmul(field, transpose(codebook))
    return wta_logits(scores, codebook, gain=16.0, offset=8.0)
```

Static manifest for this example: 2 tables, 1,792 stored float32 values, **7,168 model bytes** (codebook 3,072 B + W 4,096 B); `phase_kernel` synthesis 4,096 cosines; inference estimates 102,400 field MACs + 307,200 score MACs = 409,600 MACs for `N=400`. These are compiler estimates; runtime resource measurement belongs to `src/freefall_origin/resources.py`.

## Validation done

`lang/tests/run_tests.py` (5/5 passing):

- compiles `rhem_f.ffl`, checks manifest numbers, loads the generated module, and verifies that `synth_W(9_180_000 + seed)` is bit-identical to `freefall_origin.rhem2.fit_rhem2`, and that `predict(...)` is bit-identical to `predict_rhem2` on a dev task;
- checks generated source is standalone Python/NumPy with annotations stripped;
- checks a `cos`/`mean` kernel compiles and matches NumPy;
- checks matmul and return type/shape mismatches raise `CompileError`;
- checks unsupported loops, unknown builtins, missing param tables, and extra arguments raise `CompileError`.

## Files

- [`SPEC.md`](SPEC.md) — v0.1 language reference, builtin signatures, manifest semantics, non-goals.
- `src/fflang/compiler.py` — parser (restricted Python AST subset), shape/type checker, manifest, Python/NumPy code generator.
- `src/fflang/runtime.py` — reference runtime primitives (`phase_kernel`, `field_recall`, `wta_logits`, tensor helpers).
- `src/fflang/__main__.py`, `ffl.py` — CLI (`check`, `resources`, `compile`).
- `examples/rhem_f.ffl` — H08 Stage 2 RHEM-F example.
- `tests/run_tests.py` — pytest-free tests.

## Honest limitations

- Surface syntax is a restricted Python subset in v0.1, not a new standalone grammar; the compiler and type/resource layer are ours, the parser is Python's `ast`.
- Only a NumPy backend exists; no C/native/hardware backend, no measured speedup, no energy accounting.
- No sparse event type, training/learning primitives, or baseline library yet; RHEM-F is inference/synthesis only (zero fitted weights).
- The manifest is static accounting from declared shapes and is not a substitute for measured resources; **no claim of resource reduction follows from FFL itself**. Stage 2 RHEM-F ran on fresh held-out seeds 721–725 and H08 was **killed** (`killed_stage2_capability_parity_failed`: parity 7/8, erase75 failed; strict gate failed all 8); see `docs/STAGE2_RESULTS.md`. The pre-declared condition for Stage 3 performance work is therefore not met, and FFL remains an exploratory tool only — no C backend, speedup, energy, or frontier claim is justified.
- See `docs/STAGE3_LANGUAGE_PLAN.md` for the evaluation criteria that further language milestones would need to meet and the post-Stage-2 outcome note.
