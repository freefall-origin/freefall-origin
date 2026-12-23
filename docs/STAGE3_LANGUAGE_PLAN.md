# Cycle 3 Stage 3 (exploratory enabler) — FFL language/compiler plan

**Opened:** 2026-12-23, at the user's direction ("build a suitable language for this path even if it is built on top of one or more other languages").

**Protocol-deviation note (preserved, not overwritten):** `docs/CYCLE3_PLAN.md` originally sequenced Stage 2 (scaling/noise/varied-task checks for a surviving candidate) before Stage 3 language/compiler/hardware co-design. The user directed starting the language enabler early; we record this reordering honestly. Starting the language early did **not** count as a Stage 2 pass and did **not** justify any resource, frontier, or strong-AI claim.

**Outcome update (2026-12-23):** Stage 2 RHEM-F held-out ran under `docs/STAGE2_PROTOCOL_H08.md` and H08 was **killed** (`killed_stage2_capability_parity_failed`; see `docs/STAGE2_RESULTS.md`): parity passed 7/8 conditions but failed `noise_erase75_S0`, and the strict 80% gate failed in all 8. The pre-declared condition for Stage 3 performance work — Stage 2 survival plus a broad matched-capability resource result — is therefore **not met**. FFL v0.1 remains a retained exploratory tool/artifact; no C/native backend, speedup claim, or frontier work is justified on this evidence. H05/H07/H08 are all killed at their respective screens.

## Motivation

The surviving H08 mechanism is a phase-interference sparse memory with a field readout and winner-take-all cleanup. Expressing such mechanisms in general-purpose Python/NumPy works for prototypes but leaves type/shape safety, resource accounting, and kernel lowering implicit. A small language with the path's primitives and resource semantics first-class could make future experiments faster to specify and compare, and could later lower kernels to C/native code or dedicated hardware. That is a hypothesis about tooling usefulness; it must be measured before being claimed.

## Scope and non-claims

- **In scope (v0.1, done 2026-12-23):** FFL — a small statically typed, straight-line kernel language with `phase_kernel`, `field_recall`, `wta_logits`, dense tensor helpers, a compile-time shape/type checker, a static resource manifest (stored table bytes, parameter values, estimated MACs/cosines), and a standalone Python/NumPy code generator. Surface syntax is a restricted Python subset parsed with Python's `ast`, so v0.1 is explicitly built on top of Python/NumPy as the user allowed.
- **Validation done for v0.1:** `lang/tests/run_tests.py` 5/5 passes, including bit-identical outputs between the compiled `rhem_f.ffl` example and the `freefall_origin.rhem2` prototype on dev seed 30, exact static manifest match (`model_bytes = 7,168`, `parameters = 1,792`, estimated inference MACs 409,600 for N=400), generated-source inspection, and compile-error tests for shape/type/unsupported-construct cases. See `lang/README.md` and `lang/SPEC.md`.
- **Out of scope / not claimed:** no speedup, energy, or memory-reduction claim; no C/native/hardware backend yet; no learning/backprop primitive yet; no claim that FFL enables frontier/strong AI or that Stage 3 is justified by resource results. Energy remains unmeasured and blocks a full 80% gate pass.

## Criteria fixed for further milestones (before performance benchmarking)

Further FFL milestones are worth continuing only if:

1. **Correctness:** compiled programs match reference prototypes exactly or within pre-declared tolerance across ≥2 distinct mechanisms (currently 1: RHEM-F) and multiple seeds.
2. **Accounting fidelity:** the static manifest's stored bytes/parameters match measured model table sizes across declared configurations; mismatches are fixed in the compiler/type rules, not hand-waved.
3. **Expressivity:** FFL can express both candidate mechanisms and at least the tuned dense baselines used for fairness comparisons, without hiding operations outside the language.
4. **Backend parity:** any added backend (C/native) reproduces reference outputs within pre-declared numerical tolerance before any timing is reported.
5. **Measured resource comparison:** only after 1–4, measure generated-code wall/CPU/RSS against the reference NumPy/PyTorch implementation under `src/freefall_origin/resources.py` in isolated children with repeated trials and recorded environment. Any speedup claim is limited to the measured task/configuration and reported with energy still unmeasured.

## Planned next steps (not yet done)

1. Add a second FFL program (e.g., a dense codebook-aware baseline and/or a noisy RHEM variant) to test expressivity/accounting criteria 1–3.
2. Add a C99 backend for the hot RHEM-F field/kernel primitives (with a strict parity test before timing).
3. Revisit RHEM Stage 2 held-out run (`docs/STAGE2_PROTOCOL_H08.md`) so capability scaling/noise/varied-task evidence is not abandoned.
4. Only if broad matched-capability resource results exist should Stage 3 compiler/hardware co-design be presented as anything more than exploratory tooling.

## Files

- `lang/README.md`, `lang/SPEC.md` — overview, quick start, v0.1 specification, limitations.
- `lang/src/fflang/compiler.py`, `runtime.py`, `__main__.py`, `lang/ffl.py` — implementation and CLI.
- `lang/examples/rhem_f.ffl` — H08 Stage 2 RHEM-F example.
- `lang/tests/run_tests.py` — pytest-free tests.
