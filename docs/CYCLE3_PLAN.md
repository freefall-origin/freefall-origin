# Cycle 3 plan — 80% less of everything at matched capability

**Status (2026-12-23):** opened after v0.4.0. Stage 0 (resource harness and baseline calibration) is done. Stage 1 H05/H07 screens were killed; H08 RHEM survived the Stage 1 rule narrowly. **Stage 2 H08 RHEM-F screen ran on held-out seeds 721–725 and was killed (`killed_stage2_capability_parity_failed`)**: capability parity held in 7/8 conditions but failed `noise_erase75_S0` (F1 0.6349 vs 0.6635); strict 80% gate failed in all 8 conditions (inference wall 0.46–0.87×, model bytes 0.24–0.53×, energy unmeasured). FFL v0.1 is an exploratory language tool only. This is a pre-registered plan and target, not a general AI result.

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
- **Stage 1 — H05/H07/H08 mechanism screens (run 2026-12-22).** H05/H07 protocol `docs/STAGE1_PROTOCOL.md` (held-out 701–705); H08 protocol `docs/STAGE1_PROTOCOL_H08.md` (fresh held-out 711–715, registered before run). Results/caveats `docs/STAGE1_RESULTS.md`. H05 RVSEE solved the toy retrieval (1.000 vs dense 0.026–0.036) but failed the pre-registered inference-timing limit (1.163× vs 1.10×) and is a toy proxy; killed. H07 PREC failed capability parity (F1 0.394 vs dense MLP 0.867); killed. H08 RHEM (fixed phase-interference sparse memory, B=4, no training scenes) reached F1/PA 1.000 vs codebook-aware MLP-64 0.9749 and raw MLP-64 0.8755; training wall ~0.0009 s, peak RSS 68.0 MB, 12,288 model bytes, inference 1.636 µs/sample; **survives the Stage 1 rule** (no axis worse; ≥1.5× physical reduction on training time/RSS/inference wall) but **full 80% gate fails** on inference wall (0.454), inference CPU (quantized 0/0), parameters/model bytes (0.407); energy unmeasured. Narrow exact-codeword synthetic mechanism only; Stage 2 scaling/varied-task checks required before any broader claim. No Stage 2/3 run yet. Original rule: before any held-out run, write a protocol (task, seeds, dev/held-out split, primary metric, tolerance, baselines, resource axes); run small screens; kill if capability fails or no measured physical axis shows a credible reduction with parity on the others; report partial gates honestly, never as meeting 80%.
- **Stage 2 — scaling/noise/varied-task screen (run 2026-12-23; killed).** Protocol `docs/STAGE2_PROTOCOL_H08.md` (fresh held-out 721–725); results [`docs/STAGE2_RESULTS.md`](STAGE2_RESULTS.md). RHEM-F passed capability parity in 7/8 conditions (clean S0/S1/S2 all 1.000; flip03 0.9991 vs 0.9771; flip05 0.9949 vs 0.9380; erase50 0.8896 vs 0.8957; varied T8 1.000 vs 0.6231) but failed `noise_erase75_S0` (0.6349 vs 0.6635, gap 0.0286 > 0.01) → **`killed_stage2_capability_parity_failed`**. Strict 80% gate `fail` in all 8 conditions (inference wall ratios 0.461–0.867, model bytes 0.237–0.528, inference CPU quantized; energy unmeasured). Training wall/RSS reductions were large (0.0005–0.0015× / 0.093–0.114×) but not enough; no scaling or frontier work follows.
- **Stage 3 — language/compiler/hardware co-design (exploratory enabler started early at user direction, 2026-12-23; no performance claim).** FFL v0.1 (`lang/`, `docs/STAGE3_LANGUAGE_PLAN.md`): typed straight-line kernel language with `phase_kernel`, `field_recall`, `wta_logits` first-class, static resource manifest, and Python/NumPy codegen. Dev validation: compiled RHEM-F example bit-identical to prototype on dev seed 30; `lang/tests/run_tests.py` 5/5. This reordered Stage 3 ahead of the Stage 2 run and is recorded as a deviation. Because Stage 2 failed, the pre-declared condition for Stage 3 performance work (Stage 2 survival + broad resource result) is not met; FFL remains exploratory tooling with no C/hardware backend or speedup measurement (rule 7).
- **Stage 4 — frontier-relevance gate.** Broad multi-domain capability parity, real hardware, energy/cost measurement, independent replication; only then use "frontier/strong AI at 80% less" language.

## Candidate directions (not yet tested)

- **H05 — Relational Vector-Symbolic Event Engine (RVSEE).** Sparse event encodings bound into role–filler hypervectors; unbinding + associative cleanup; local error-gated memory updates. First screen: compositional relational retrieval with unseen role/filler combinations vs tuned dense MLP (and tiny transformer where feasible), with the full resource vector.
- **H07 — Predictive Reservoir Event Computer (PREC).** Fixed sparse recurrent reservoir; only a small predictive readout adapts locally when surprised. First screen: delayed sparse sequence/copy task vs tuned GRU / MLP-window baselines, with the full resource vector. (Stage 1 killed on capability parity.)
- **H08 — Resonant Holographic Event Memory (RHEM).** Fixed phase-interference memory: sparse event codewords written into position-dependent oscillator phases, linearly superposed, recalled by phase-conjugate matched filtering and winner-take-all cleanup; no backprop or training scenes. Distinct from the earlier un-tested legacy "H08 SEG" label in the vault hypothesis list. First screen PREC-1 with fresh held-out 711–715: F1/PA 1.000, survives Stage 1 rule, full 80% gate fails; needs Stage 2 scaling/noisy-input/varied-task checks.
- **Cross-cutting — resource-aware language/compiler.** If event-sparse/local-learning candidates show a signal, explore an explicit resource-contract DSL/compiler (sparse event graphs, memory layout, local updates) and measure compile/runtime/memory effects. Do not start a language on the basis that it sounds helpful; start it when a measured bottleneck or architecture needs it.

## Stage 1 kill criteria (pre-declared)

For a first H05/H07 screen, stop the candidate if any of the following holds:

- capability parity fails on held-out seeds;
- no measured physical axis (wall, CPU, memory, energy where available) shows at least a 1.5× reduction while other measured axes stay within parity (no axis worse than baseline);
- results hold only on a toy proxy with no plausible path to a scaling test.

These are kill criteria, not success claims. The 80% gate remains the eventual target, not an automatic outcome of surviving Stage 1.

## Current baseline calibration (R0)

See `docs/RESULTS.md` and `results/r0_resource_profile.json`. R0 confirms the harness records capability, physical resources, logical counters, unmeasured energy reasons, and gate diagnostics for the existing E6 models. It does not demonstrate any new architecture or progress toward the 80% target.
