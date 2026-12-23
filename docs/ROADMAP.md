# 90-day roadmap (starting from v0.1)

The dates are relative (Day 0 = 2026-12-22) and are a plan, not completed work. A failed experiment is a valid reason to change direction.

## Current cycle (post-v0.4.0) — Cycle 3: 80% less of everything at matched capability

Opened 2026-12-22 after the negative E4–E6 bounded falsification cycle. Target: matched or greater capability at ≤20% of a tuned baseline on every measured resource axis, via a different architecture and (if justified by profiling) a new language/compiler/hardware mapping. See `docs/CYCLE3_PLAN.md`.

- **Stage 0 (done):** pre-registered gate + resource harness (`src/freefall_origin/resources.py`), R0 baseline calibration (`experiments/run_resource_profile.py`, `results/r0_resource_profile.json`). R0 is not candidate evidence.
- **Stage 1 (run 2026-12-22):** pre-registered H05/H07 screens in `docs/STAGE1_PROTOCOL.md` and H08 RHEM in `docs/STAGE1_PROTOCOL_H08.md`; results in `docs/STAGE1_RESULTS.md`. H05 RVSEE solved the toy retrieval but failed the inference-timing rule; H07 PREC failed capability parity; both killed. H08 RHEM is the first Stage 1 survivor (Phase 1 synthetic PREC-1: F1/PA 1.000 on fresh seeds 711–715 vs codebook-aware MLP-64 0.9749; 0.0009 s training, 68 MB RSS, 12,288 bytes, 1.636 µs/sample) but still fails the strict 80% gate on inference/model-size axes and has unmeasured energy. It is a narrow exact-codeword mechanism signal, not a general capability claim.
- **Stage 2 (run 2026-12-23; killed):** RHEM-F scaling/noise/varied-timing screen in `docs/STAGE2_PROTOCOL_H08.md` (fresh held-out 721–725, 8 conditions, tuned dense linear/MLP codebook-aware baselines); results `docs/STAGE2_RESULTS.md`. Parity passed 7/8 but failed `noise_erase75_S0` (F1 0.6349 vs 0.6635) → `killed_stage2_capability_parity_failed`; strict 80% gate failed in all 8 conditions (inference wall 0.46–0.87×, model bytes 0.24–0.53×, energy unmeasured). No scaling or frontier work follows. Exploratory Stage 3 language enabler FFL v0.1 was started early at user direction (`lang/`, `docs/STAGE3_LANGUAGE_PLAN.md`) — a recorded protocol deviation and tooling only; Stage 2 failure means no Stage 3 performance claim is justified. No frontier/strong-AI claim before broad capability parity, real hardware/energy/cost measurement, and independent replication.

## Cycle 4 — H13 GCPC Stage 1 (run 2026-12-23; killed at Stage 1B)

Opened at user direction to test learning/composition/generation rather than memorization. **H13 — Growing Compositional Program Circuit (GCPC)** Stage 1 protocol was registered in `docs/STAGE1_PROTOCOL_H13.md` before any held-out run (dev seeds 40–42; fresh held-out 731–735; RuleWorld execution + generation splits; tuned dense/memorizer baselines; anti-memorization margins; ablations; resource screen; kill criteria). Results in `docs/STAGE1_RESULTS_H13.md` and `results/h13_stage1_results.json` (dev selections `results/h13_stage1_dev.json`). **Stage 1A passed all capability, anti-memorization, ablation, and novelty gates** (GCPC 1.000 accuracy on all 7 execution splits vs best dense 0.056–0.951; 1.000 valid novel generation on both generation splits vs best dense 0.074; unit-deletion/no-growth/composition-off ablations passed). **Stage 1B killed H13** (`killed_stage1_resource_failed`): on `unseen_pairs`, mean inference wall ratio vs dense_mlp was 1.246 > 1.10 (candidate 3.142 µs/sample mean vs 2.522 µs; driven by one seed-735 outlier of 11.13 µs; the other four seeds were 1.13–1.16 µs, faster than dense_mlp's 2.3–2.8 µs). No threshold change or rerun was made after seeing held-out results. The strict 80% gate failed in all 9 splits (energy unmeasured; identical `training_examples`/`training_data_bytes`; several timing axes above 0.20). Per protocol, H13 is killed at Stage 1: no Stage 2, scaling, language/backend, or hardware work follows. RuleWorld is a narrow synthetic domain; no novelty, creativity, or frontier claim is made.

## Cycle 5 — H14 LCC Stage 1 (run 2026-12-23; killed at Stage 1B)

Broader-fields portfolio selected **H14 — Local Causal Circuit (LCC)** on synthetic **CausalWorld** (causal inference / SCMs). Pre-registered protocol in `docs/STAGE1_PROTOCOL_H14.md` before any held-out run (original commit `a01d290`; Amendment 1 reduced timed trials from 5 to 3 before any run, `8a262b7`; Amendment 2 disclosed a run-1 aggregation crash before any results file existed, `6e4bec2`): dev seeds 50–52; fresh held-out 741–745; 5 binary variables, 8 mechanism types, 4,000 observational samples per training SCM; 6 EXEC splits (`seen_graphs`, `unseen_graphs`, `deep_chains`, `unseen_queries` double interventions, `confounded`, `renamed_unseen`) + 2 GEN splits; dense MLP/GRU/Transformer and exact/kNN memorizer baselines; unit-deletion/composition-off/conditioning ablations; robust timing (median of 3 trials, median over 5 seeds). Results in `docs/STAGE1_RESULTS_H14.md` and `results/h14_stage1_results.json` (dev `results/h14_stage1_dev.json`). **Stage 1A passed all capability, anti-memorization, renaming, ablation, and generation gates**: LCC 1.000 `dist_acc` on all 8 splits; best dense per split 0.489 (`seen_graphs` `dense_gru`) and 0.000–0.001 on non-seen splits; best memorizer ≤0.017 on non-seen splits; anti-memory margins +0.983 to +1.000; generation validity 0.966/0.967; ablations unit-deletion mean drop 0.4195 (8/8 types ≥0.10), composition-off drop 0.995, conditioning TV increase 0.229 / accuracy drop 0.570. **Stage 1B killed H14** (`killed_stage1_resource_failed`): on 7 of 8 splits (`unseen_graphs`, `deep_chains`, `unseen_queries`, `confounded`, `renamed_unseen`, `gen_unseen`, `gen_renamed`) the robust inference-wall ratio vs `dense_mlp` was 1.41–2.11× > 1.10×; only `seen_graphs` (comparator `dense_gru`) passed survival. Training wall (~0.006×), model bytes (176 vs 44,416), peak RSS (~0.086×), parameters, logical MACs, and update writes strongly favored LCC, but did not override the timing rule. Strict 80% gate failed in all 8 splits (inference wall/CPU, 400× training examples, ~4.6–4.7× training data bytes; energy unmeasured). Per protocol H14 is killed at Stage 1: no Stage 2, scaling, language/backend, or hardware work follows. CausalWorld is a narrow synthetic domain; no novelty, creativity, or frontier claim is made.

## Cycle 6 — Fast & Compact Learning Lab (Stage 0 dev sanity done; Stage 1 diagnostic complete: `coverage_not_supported`, 2026-12-23)

After H14's Stage 1B kill, user directed fallback to the conventional backprop-trained approach with a new ideal controlled environment, targeting two separate problems: (1) much faster learning from few examples/steps rather than thousands of epochs ("says Hi" is only a sanity milestone; adult-human analogy is motivation only, not a claim); (2) parameter/size efficiency for large-model training cost. Plan `docs/CYCLE6_PLAN.md`; Stage 0 core testbed built (`fcll.py`, `fcll_baselines.py`, `experiments/run_fcll_stage0.py`) and run on dev seeds 60–62 only: `docs/STAGE0_RESULTS_FCLL.md`, `results/fcll_stage0_dev.json`, smoke tests 23/23. Greeting sanity solved by both models (not evidence); rule induction partially learned by Transformer (eval 0.359, held-out rule 0.214) vs MLP near chance; commands seen/renamed ~0.81–0.89 but unseen depth 0.156 for both. Energy `null`.

**Stage 1 depth-coverage diagnostic completed:** protocol pre-registered in `docs/STAGE1_PROTOCOL_FCLL.md` (version `fcll-stage1-diagnostic-v1`, registration commit `a9b4fd1`), runner `experiments/run_fcll_stage1.py`, fresh held-out seeds 761–765 run once (20 isolated children; no amendments). Results `docs/STAGE1_RESULTS_FCLL.md`, raw `results/fcll_stage1_results.json`: **both models `coverage_not_supported`**. `tiny_transformer` near 0.128→0.263 (paired +0.134), extrap 0.056→0.131; `dense_mlp` near 0.116→0.266 (+0.150), extrap 0.031→0.125; near mastery and extrap criteria failed; cover lowered seen/train exact accuracy. Dev diagnostic (seeds 60–62) was also `coverage_not_supported`; thresholds unchanged. No Stage 2 modification selected; no H15 hypothesis; no capability/fast-learning/parameter-efficiency claim; energy `null`. Staging: Stage 0 testbed/sanity → Stage 1 pre-registered diagnostic (complete, negative/inconclusive) → Stage 2 one modification at a time only after a new specific bottleneck is pre-registered → Stage 3 scaling only after a narrow Stage 2 win.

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
