# 90-day roadmap (starting from v0.1)

The dates are relative (Day 0 = 2026-12-22) and are a plan, not completed work. A failed experiment is a valid reason to change direction.

## Current cycle (post-v0.4.0) — Cycle 3: 80% less of everything at matched capability

Opened 2026-12-22 after the negative E4–E6 bounded falsification cycle. Target: matched or greater capability at ≤20% of a tuned baseline on every measured resource axis, via a different architecture and (if justified by profiling) a new language/compiler/hardware mapping. See `docs/CYCLE3_PLAN.md`.

- **Stage 0 (done):** pre-registered gate + resource harness (`src/freefall_origin/resources.py`), R0 baseline calibration (`experiments/run_resource_profile.py`, `results/r0_resource_profile.json`). R0 is not candidate evidence.
- **Stage 1 (run 2026-12-22):** pre-registered H05/H07 screens in `docs/STAGE1_PROTOCOL.md` and H08 RHEM in `docs/STAGE1_PROTOCOL_H08.md`; results in `docs/STAGE1_RESULTS.md`. H05 RVSEE solved the toy retrieval but failed the inference-timing rule; H07 PREC failed capability parity; both killed. H08 RHEM is the first Stage 1 survivor (Phase 1 synthetic PREC-1: F1/PA 1.000 on fresh seeds 711–715 vs codebook-aware MLP-64 0.9749; 0.0009 s training, 68 MB RSS, 12,288 bytes, 1.636 µs/sample) but still fails the strict 80% gate on inference/model-size axes and has unmeasured energy. It is a narrow exact-codeword mechanism signal, not a general capability claim.
- **Stage 2 (run 2026-12-23; killed):** RHEM-F scaling/noise/varied-timing screen in `docs/STAGE2_PROTOCOL_H08.md` (fresh held-out 721–725, 8 conditions, tuned dense linear/MLP codebook-aware baselines); results `docs/STAGE2_RESULTS.md`. Parity passed 7/8 but failed `noise_erase75_S0` (F1 0.6349 vs 0.6635) → `killed_stage2_capability_parity_failed`; strict 80% gate failed in all 8 conditions (inference wall 0.46–0.87×, model bytes 0.24–0.53×, energy unmeasured). No scaling or frontier work follows. Exploratory Stage 3 language enabler FFL v0.1 was started early at user direction (`lang/`, `docs/STAGE3_LANGUAGE_PLAN.md`) — a recorded protocol deviation and tooling only; Stage 2 failure means no Stage 3 performance claim is justified. No frontier/strong-AI claim before broad capability parity, real hardware/energy/cost measurement, and independent replication.

## Cycle 4 — H13 GCPC Stage 1 (run 2026-12-23; killed at Stage 1B)

Opened at user direction to test learning/composition/generation rather than memorization. **H13 — Growing Compositional Program Circuit (GCPC)** Stage 1 protocol was registered in `docs/STAGE1_PROTOCOL_H13.md` before any held-out run (dev seeds 40–42; fresh held-out 731–735; RuleWorld execution + generation splits; tuned dense/memorizer baselines; anti-memorization margins; ablations; resource screen; kill criteria). Results in `docs/STAGE1_RESULTS_H13.md` and `results/h13_stage1_results.json` (dev selections `results/h13_stage1_dev.json`). **Stage 1A passed all capability, anti-memorization, ablation, and novelty gates** (GCPC 1.000 accuracy on all 7 execution splits vs best dense 0.056–0.951; 1.000 valid novel generation on both generation splits vs best dense 0.074; unit-deletion/no-growth/composition-off ablations passed). **Stage 1B killed H13** (`killed_stage1_resource_failed`): on `unseen_pairs`, mean inference wall ratio vs dense_mlp was 1.246 > 1.10 (candidate 3.142 µs/sample mean vs 2.522 µs; driven by one seed-735 outlier of 11.13 µs; the other four seeds were 1.13–1.16 µs, faster than dense_mlp's 2.3–2.8 µs). No threshold change or rerun was made after seeing held-out results. The strict 80% gate failed in all 9 splits (energy unmeasured; identical `training_examples`/`training_data_bytes`; several timing axes above 0.20). Per protocol, H13 is killed at Stage 1: no Stage 2, scaling, language/backend, or hardware work follows. RuleWorld is a narrow synthetic domain; no novelty, creativity, or frontier claim is made.

## Cycle 5 — H14 LCC Stage 1 (protocol registered 2026-12-23; untested)

Broader-fields portfolio selected **H14 — Local Causal Circuit (LCC)** on synthetic **CausalWorld** (causal inference / SCMs). Pre-registered protocol in `docs/STAGE1_PROTOCOL_H14.md` before any held-out run: dev seeds 50–52; fresh held-out 741–745; 5 binary variables, 8 mechanism types, 4,000 observational samples per training SCM; 6 EXEC splits (`seen_graphs`, `unseen_graphs`, `deep_chains`, `unseen_queries` double interventions, `confounded`, `renamed_unseen`) + 2 GEN splits; dense MLP/GRU/Transformer and exact/kNN memorizer baselines; unit-deletion/composition-off/conditioning ablations; robust timing (median of 5 trials, median over 5 seeds). No H14 implementation, dev run, held-out run, or result exists yet; no novelty/frontier/80% claim.

## Days 1–15 — Replicate and falsify v0.1

- Re-run E1–E6 on a second machine and check seed stability.
- Add stronger alternative baselines: Hopfield/modern Hopfield associative memory, hyperdimensional computing prototypes, sparse logistic regression, and a small spiking/reservoir predictor if feasible. (E4 learning curves and matched-budget comparisons are done and negative for PG-PAN's efficiency claims; see `docs/RESULTS.md`.)
- Write a public replication note including negative results.
- Open GitHub repository with v0.1 code, docs, issue templates, and a tagged release.

## Days 16–30 — Stress the gate

- **Done (E5, v0.4):** tested five abrupt switches, gradual drift, capacity/load sweep, and XOR control. Gate survives relative to ungated local learning but fails XOR and shows no advantage over tuned dense baselines. See `docs/RESULTS.md`.
- Compare gate statistics: absolute residual, standardized residual, loss, margin, posterior variance (not yet done).
- Quantify calibration (`ECE`, Brier, BCE) and attempt a bias-corrected gate.
- Sweep codeword overlap, active-bit density, and higher-order transition rules; document where the single layer breaks.

## Days 31–50 — Deepen the mechanism

- Prototype a two-layer local predictive stack with per-layer residuals and sparse events (no backprop). Determine whether layer-wise local training works at all.
- Add eligibility traces for delayed targets and compare with a GRU/MLP window baseline.
- Characterize memory capacity and interference of `W` under overlapping patterns.
- Formalize the thresholded stochastic update and state convergence conditions or counterexamples.

## Days 51–70 — Natural data and hardware-aware evaluation

- **Done (E6, v0.4, negative):** eventized handwritten digits (`sklearn.load_digits`) vs tuned dense baselines; dense linear/MLP match or beat local on F1, pattern accuracy, and BCE with no decisive wall-time disadvantage. See `docs/RESULTS.md`.
- Measure CPU/GPU wall time, energy where available, instruction counts, and memory footprint (not done; E6 wall time only).
- Quantize weights and simulate event-driven hardware cost; decide whether hardware co-design is worth pursuing.

## Days 71–90 — Decide and communicate

- **Decision after E6 (2026-12-22): no PG-PAN scaling.** E4–E6 did not establish a robust advantage over tuned dense baselines. Publish the negative/mechanism report (v0.4) and pivot to the next hypotheses (H05 relational/vector-symbolic event engine, H07 predictive reservoir event computer) rather than investing in T4/frontier-model scaling of PG-PAN. Cycle 3 opened under the 80% resource target (see top section and `docs/CYCLE3_PLAN.md`).
- If no: publish a negative report and pivot to the next hypothesis from the backlog (for example, relational VSA or morphogenetic associative automata).
- If yes: write a workshop preprint with a reproducibility package and launch a call for falsification/replications.
- Update roadmap, contribution guide, and research log with the evidence.
