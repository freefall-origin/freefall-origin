# Cycle 3 plan — 80% less of everything at matched capability

**Status (2026-12-22):** opened after v0.4.0. Stage 0 (resource harness and baseline calibration) is implemented; no candidate architecture has been run yet. This is a pre-registered plan and target, not a result.

## North-star target

After the negative E4–E6 bounded falsification cycle, the program pivots away from scaling PG-PAN and toward a stricter objective:

> At **matched or greater capability**, a candidate system should use **≤20% of a tuned conventional baseline** on **every** measured resource axis — an 80% reduction across the board — via a genuinely different architecture and, if needed, a new language/compiler/hardware mapping.

The hard clause is *except strength*: an 80% smaller model that is weaker does not count. Capability parity must be pre-registered and measured before resources are interpreted.

## Resource axes and measurement

| Axis | How it is measured | Notes |
|---|---|---|
| Capability | Pre-registered task metric(s), held-out seeds, parity tolerance | Task-specific; no single number defines "strength" |
| Training wall time | `perf_counter()` around training | Median of repeated trials; isolated child process |
| Training CPU time | `process_time()` around training | Captures multi-threaded CPU work |
| Training peak RSS | 5 ms RSS sampling + OS process high-water mark | Includes imports/data loaded before the timed region; also record RSS delta |
| Inference wall/CPU per sample | Separate timed inference call divided by test samples | Reported separately from training |
| Inference peak RSS | Sampled RSS during inference | Same process caveats as training |
| Training/inference energy (J) | Not instrumented on this CPU-only laptop | `null` + reason; **blocks a full gate PASS** |
| Logical forward MACs | Candidate-supplied counter | Audited but not treated as physical compute |
| Logical update writes | Candidate-supplied counter | Units differ across stacks; reported separately |
| Parameters / model bytes | Stored float count / bytes | Sparse/compressed storage must be measured explicitly |
| Training examples / data bytes | Count / array bytes seen | Lower means less data, but capability must hold |
| Hardware/cost/engineering | Not yet in harness | Must be added before any frontier-cost claim |

The harness lives in `src/freefall_origin/resources.py`. It records environment metadata, raw repeats, unmeasured reasons, and gate diagnostics. `psutil` is optional for memory sampling; when absent, memory axes are marked unmeasured rather than guessed.

### Gate rule

`evaluate_resource_gate(baseline, candidate, capability_ok=...)` returns:

- **`pass`** only if capability parity passes **and** every required axis is measured **and** candidate/baseline ≤ `0.20` on every axis.
- **`fail`** if capability parity fails or any measured axis exceeds `0.20`.
- **`incomplete`** if capability passes and no axis fails, but at least one required axis is unmeasured.

Missing or unmeasured axes are never treated as a pass. Every report lists ratios, raw values, failed axes, unmeasured axes, and reasons.

## Protocol rules (fixed before candidate runs)

1. **Fair baselines:** dense/alternative baselines are tuned on development seeds only, then compared on fresh held-out seeds. Never compare against an untuned 20-epoch baseline, an ungated local learner, or a strawman stack.
2. **Capability first:** a candidate that misses the pre-registered capability parity tolerance is stopped regardless of resource numbers.
3. **Physical over logical:** counted MACs and writes are supporting counters only. E4/E6 showed they are not a practical compute proxy. Wall/CPU/memory/energy measurements decide physical claims.
4. **Honest stack accounting:** absolute process RSS includes framework/runtime overhead; report it alongside RSS delta, model bytes, and hardware/software versions. Do not compare NumPy-only memory to PyTorch-only memory as if it were an algorithmic effect without noting the runtime confound.
5. **Measurement noise:** the current laptop is a shared host. Timing uses isolated child processes, a warm-up, repeated trials, median + raw spreads, and recorded load caveats. A final gate PASS requires a quiet/dedicated environment and energy instrumentation.
6. **No hidden amendments:** every protocol change, failed run, and negative result is kept in `results/`, `docs/RESULTS.md`, `docs/LIMITATIONS.md`, and the vault `FAILURES`/`RESEARCH_LOG` notes.
7. **Language/compiler discipline:** a new language/compiler is a workstream, not evidence. It must show measured gains in memory traffic, latency, energy, or development cost; it cannot be counted toward the 80% claim otherwise.

## Stages

- **Stage 0 — resource harness + baseline calibration (done, 2026-12-22).** `experiments/run_resource_profile.py` profiles the existing E6 models on held-out seeds 601–605 in isolated child processes and writes `results/r0_resource_profile.json`. This is calibration only, not candidate evidence.
- **Stage 1 — H05/H07 mechanism screens (run 2026-12-22; both killed).** Protocol `docs/STAGE1_PROTOCOL.md`; results/caveats `docs/STAGE1_RESULTS.md`. H05 RVSEE solved the held-out toy retrieval (1.000 vs dense 0.026–0.036) but failed the pre-registered inference-timing limit (1.163× vs 1.10×) and is a toy proxy. H07 PREC failed capability parity (F1 0.394 vs dense MLP 0.867). No Stage 2/3 started. Original rule: before any held-out run, write a protocol (task, seeds, dev/held-out split, primary metric, tolerance, baselines, resource axes) for H05 and/or H07. Run small screens; kill if capability fails or if no measured physical axis shows a credible reduction with parity on the others. Report partial gates as **incomplete**, never as meeting 80%.
- **Stage 2 — scaling check.** For surviving candidates, test at ≥3 sizes/scales and multiple seeds; check whether resource ratios improve or degrade with scale at matched capability. A single small point is not enough.
- **Stage 3 — language/compiler/hardware co-design.** Only if a candidate shows a resource signal or profiling shows runtime/layout overhead dominates, build a resource-aware DSL/compiler and measure its effect separately from the architecture.
- **Stage 4 — frontier-relevance gate.** Broad multi-domain capability parity, real hardware, energy/cost measurement, independent replication; only then use "frontier/strong AI at 80% less" language.

## Candidate directions (not yet tested)

- **H05 — Relational Vector-Symbolic Event Engine (RVSEE).** Sparse event encodings bound into role–filler hypervectors; unbinding + associative cleanup; local error-gated memory updates. First screen: compositional relational retrieval with unseen role/filler combinations vs tuned dense MLP (and tiny transformer where feasible), with the full resource vector.
- **H07 — Predictive Reservoir Event Computer (PREC).** Fixed sparse recurrent reservoir; only a small predictive readout adapts locally when surprised. First screen: delayed sparse sequence/copy task vs tuned GRU / MLP-window baselines, with the full resource vector.
- **Cross-cutting — resource-aware language/compiler.** If event-sparse/local-learning candidates show a signal, explore an explicit resource-contract DSL/compiler (sparse event graphs, memory layout, local updates) and measure compile/runtime/memory effects. Do not start a language on the basis that it sounds helpful; start it when a measured bottleneck or architecture needs it.

## Stage 1 kill criteria (pre-declared)

For a first H05/H07 screen, stop the candidate if any of the following holds:

- capability parity fails on held-out seeds;
- no measured physical axis (wall, CPU, memory, energy where available) shows at least a 1.5× reduction while other measured axes stay within parity (no axis worse than baseline);
- results hold only on a toy proxy with no plausible path to a scaling test.

These are kill criteria, not success claims. The 80% gate remains the eventual target, not an automatic outcome of surviving Stage 1.

## Current baseline calibration (R0)

See `docs/RESULTS.md` and `results/r0_resource_profile.json`. R0 confirms the harness records capability, physical resources, logical counters, unmeasured energy reasons, and gate diagnostics for the existing E6 models. It does not demonstrate any new architecture or progress toward the 80% target.
