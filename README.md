# FreeFall Origin — PG-PAN minimal prototype

**Status:** research prototype · **Version:** 0.4.0 · **License:** Apache-2.0 (code) / CC-BY-4.0 (docs)

FreeFall Origin is an open research program investigating computational foundations for artificial intelligence that are not simply another Transformer, scaled language model, or minor neural-network variant. This repository contains a minimal, reproducible prototype and its fairness tests.

It tests one narrow principle: **precision-gated predictive associative computation** (working name **PG-PAN**). A sparse event vector is mapped to predictions through a local predictive matrix; a unit emits a weight update only when its prediction error exceeds a threshold. Memory and computation share the same matrix. There is no backpropagation, no separate optimizer state, and no deep error transport.

> **Honest scope (final after E4/E5/E6).** This is not a validated general AI architecture and it has **no demonstrated accuracy or efficiency advantage over tuned dense backpropagation baselines**. On a synthetic sparse-event prediction task, a tuned one-pass dense Adam baseline matches or slightly beats PG-PAN, is better calibrated, and is over an order of magnitude faster in CPU wall time. Stress tests show the gate robustly cuts writes and speeds recovery *relative to ungated local learning*, but not against tuned dense baselines, and the linear predictor fails a non-additive XOR control. On a bounded natural eventized handwritten-digit task (E6), tuned one-pass dense linear and MLP-64 baselines beat or match PG-PAN on accuracy/calibration with no decisive wall-time disadvantage. See [docs/RESULTS.md](docs/RESULTS.md), [docs/ASSESSMENT.md](docs/ASSESSMENT.md), and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Current cycle (post-v0.4.0) — Cycle 3: 80% less of everything at matched capability

After the negative E4–E6 bounded falsification cycle, the program pivots away from scaling PG-PAN and opens **Cycle 3** under a stricter target: at matched or greater capability, a candidate architecture should use **≤20% of a tuned conventional baseline on every measured resource axis** (≥80% reduction across the board), with a new language/compiler/hardware mapping if that is what it takes.

- Pre-registered plan and gate rules: [`docs/CYCLE3_PLAN.md`](docs/CYCLE3_PLAN.md)
- Resource-complete harness: `src/freefall_origin/resources.py` (wall/CPU time, sampled RSS, logical counters, unmeasured-axis reasons, and gate evaluation)
- Stage 0 baseline calibration: [`docs/RESULTS.md`](docs/RESULTS.md), `results/r0_resource_profile.json`
- Stage 2 results: [`docs/STAGE2_RESULTS.md`](docs/STAGE2_RESULTS.md). H08 RHEM-F was **killed at Stage 2** (`killed_stage2_capability_parity_failed`): held-out seeds 721–725, parity passed in 7/8 conditions but failed `noise_erase75_S0` (F1 0.6349 vs best dense baseline 0.6635, gap > 0.01); the strict 80% gate failed in all 8 conditions (inference wall ratios 0.46–0.87, model bytes 0.24–0.53; energy unmeasured). No scaling of RHEM or frontier work follows.
- Exploratory Stage 3 enabler: FFL v0.1 (`lang/`, [`docs/STAGE3_LANGUAGE_PLAN.md`](docs/STAGE3_LANGUAGE_PLAN.md)) is a Python/NumPy-hosted typed kernel language built at user direction and verified bit-identical to the RHEM-F prototype on a dev seed. It is tooling only; Stage 2 did not survive, so no Stage 3 performance claim is justified.

## Cycle 4 — H13 GCPC Stage 1 screen (killed at Stage 1B; 2026-12-23)

Cycle 4 opened a new hypothesis at user direction: **H13 — Growing Compositional Program Circuit (GCPC)** — testing whether a sparse, growable circuit can learn reusable local rules, compose them into unseen programs, and generate verified novel outputs, with memorization made to fail by construction. Pre-registered Stage 1 protocol: [`docs/STAGE1_PROTOCOL_H13.md`](docs/STAGE1_PROTOCOL_H13.md) (dev seeds 40–42; fresh held-out 731–735; RuleWorld execution + generation splits; tuned dense and memorizer baselines; anti-memorization margins, causal ablations, resource screen, kill criteria). Held-out results: [`docs/STAGE1_RESULTS_H13.md`](docs/STAGE1_RESULTS_H13.md), raw `results/h13_stage1_results.json`; dev tuning `results/h13_stage1_dev.json`. **H13 passed all Stage 1A capability/anti-memorization/ablation/novelty gates** (GCPC 1.000 exact accuracy on all 7 execution splits vs best dense 0.056–0.951; 1.000 valid novel generation on both generation splits vs best dense 0.074; all ablations passed) **but was killed at Stage 1B** (`killed_stage1_resource_failed`): on `unseen_pairs`, mean inference wall was 1.246× dense_mlp (limit 1.10×), driven by one host-timing outlier (per-seed candidate 1.13–1.16 µs on four seeds, 11.13 µs on one). The strict 80% gate failed in all 9 splits (energy unmeasured; `training_examples`/`training_data_bytes` = 1.00 by design; some timing axes > 0.20). No Stage 2, scaling, language/backend, or frontier work follows; RuleWorld is a narrow synthetic domain and no novelty, creativity, or frontier claim is made.

## Cycle 6 — Fast & Compact Learning Lab (Stage 0 dev sanity; Stage 1 `coverage_not_supported`; Stage 2 data-vs-steps scaling diagnostic all arms `not_supported`; no capability claim yet)

After H14's Stage 1B kill, Cycle 6 pivots from alternative-architecture screens to the **conventional backprop-trained approach**, targeting two separate problems: (1) **learning speed / sample efficiency** — few examples/steps rather than thousands of epochs ("says Hi" is only a sanity milestone; adult-human analogy is motivation only, not a claim); (2) **parameter/size efficiency** for large-model training cost. Plan: [`docs/CYCLE6_PLAN.md`](docs/CYCLE6_PLAN.md). **Stage 0 core testbed is implemented and run on dev seeds 60–62 only** ([`docs/STAGE0_RESULTS_FCLL.md`](docs/STAGE0_RESULTS_FCLL.md), `results/fcll_stage0_dev.json`, smoke tests 23/23): fixed dense MLP and tiny Transformer baselines trained with backprop + Adam on a greeting sanity task (solved by both, not evidence), few-shot rule induction (Transformer eval 0.359, held-out rule 0.214; MLP 0.026), and compositional commands (seen/renamed exact 0.81–0.89; unseen depths 0.156 for both). Full per-epoch curves, steps-to-threshold, params/bytes/wall/CPU/RSS logged; energy `null`.

**Stage 1 depth-coverage diagnostic:** protocol pre-registered before held-out in [`docs/STAGE1_PROTOCOL_FCLL.md`](docs/STAGE1_PROTOCOL_FCLL.md) (version `fcll-stage1-diagnostic-v1`, registration commit `a9b4fd1`); fresh held-out seeds **761–765** run once, 20 isolated children, no amendments. Results: [`docs/STAGE1_RESULTS_FCLL.md`](docs/STAGE1_RESULTS_FCLL.md), raw `results/fcll_stage1_results.json`. At fixed 480-example/30-epoch budget, covering depths 3–4 (`cover`) raises near-depth (3–4) exact accuracy only from 0.128→0.263 for `tiny_transformer` (paired +0.134) and 0.116→0.266 for `dense_mlp` (+0.150), and depth-5 extrapolation only to 0.131/0.125; **both models label `coverage_not_supported`** (all pre-registered criteria failed: near gain <0.20, near <0.80, extrap <0.50). `cover` lowers seen/renamed/training exact accuracy at fixed epochs (train exact 0.712/0.629 vs 0.982/0.890). Exploratory ridge probes show partial first-token readability; unit-deletion effects are near zero (Transformer 0.000) or small (MLP). Dev diagnostic (seeds 60–62) was also `coverage_not_supported`; thresholds unchanged after dev or held-out. **No H15 hypothesis, no Stage 2 modification selected, no fast-learning/parameter-efficiency/capability claim; energy `null`; H14/H13/H08/H05/H07 remain killed.** Staging: Stage 0 testbed/sanity → Stage 1 pre-registered diagnostic (complete, negative/inconclusive) → Stage 2 pre-registered data-vs-steps scaling diagnostic (complete, all arms `not_supported`) → Stage 3 one modification at a time only after a specific bottleneck is confirmed (not triggered) → Stage 4 scaling only after a narrow win (not triggered).

**Stage 2 data-vs-steps scaling diagnostic (completed; all arms `not_supported` for both models):** [`docs/STAGE2_PROTOCOL_FCLL.md`](docs/STAGE2_PROTOCOL_FCLL.md) (version `fcll-stage2-scaling-v1`, registration commit `2ffeb3691046e9b943dc4b09bba74c5b8099d694`) and [`docs/STAGE2_RESULTS_FCLL.md`](docs/STAGE2_RESULTS_FCLL.md) (raw held-out `results/fcll_stage2_results.json`, raw dev `results/fcll_stage2_dev.json`). Single question: is the Stage 1 near/extrapolation failure explained by too few unique examples or too few optimizer steps? Arms (all depths 0–4): `base` 480×30 (450 steps), `data30_1ep` 14,400×1 (450 steps, same-budget diversity), `steps4` 480×120 (1,800 steps), `data4` 1,920×30 (1,800 steps), `data15` 7,200×8 (1,800 steps; primary). Same fixed models/optimizer; thresholds near gain ≥0.20, near ≥0.80, extrap ≥0.50; no tuning after dev/held-out; energy `null`; no H15/capability/efficiency claim.

Official dev diagnostic (seeds 60–62 only; Colab CPU runtime, 30 isolated children, 486.9 s, `--workers 2`): all four non-base arms `not_supported` for both models; Transformer near base 0.281 → `data30_1ep` 0.333 (+0.052), `steps4` 0.312 (+0.031), `data4` 0.391 (+0.109), `data15` 0.453 (+0.172, largest gain but below 0.20), extrap base 0.188 → `data15` 0.234; MLP near 0.323 → `data15` 0.339 (+0.016). Thresholds unchanged.

Held-out diagnostic (fresh seeds 771–775; one official run, 50 isolated children, 836.8 s, `--workers 2` on the Colab CPU runtime; strict single-run protocol, thresholds unchanged): **all four non-base arms `not_supported` for both models; primary/replication `data15_not_supported`.** `tiny_transformer` near: `base` 0.216 → `data30_1ep` 0.247 (+0.031), `steps4` 0.244 (+0.028), `data4` 0.341 (+0.125), `data15` 0.366 (+0.150); `data15` extrap 0.166 → 0.212. `dense_mlp` near: `base` 0.244 → `data30_1ep` 0.256 (+0.013), `steps4` 0.253 (+0.009), `data4` 0.259 (+0.016), `data15` 0.297 (+0.053); `data15` extrap 0.103 → 0.203. Near <0.80 and extrap <0.50 everywhere. `steps4` (1,350 extra steps on 480 examples) drove Transformer train exact to 0.987 with worse held-out loss and no near/extrap gain; data-rich arms gained most near accuracy after the 450-step milestone. Negative/inconclusive scaling diagnostic: no threshold changed, no rerun, no Stage 2 mechanism modification selected, no H15, no fast-learning/parameter-efficiency/capability/novelty claim; energy `null`; H14/H13/H08/H05/H07 remain killed.

## Cycle 5 — H14 LCC Stage 1 screen (killed at Stage 1B; 2026-12-23)

Cycle 5 opened **H14 — Local Causal Circuit (LCC)** on a new synthetic causal-inference domain (**CausalWorld**): learn local conditional mechanism tables from observational data, compose them on unseen causal graphs by do-surgery, and answer interventional distribution queries / generate valid interventional samples. Pre-registered Stage 1 protocol: [`docs/STAGE1_PROTOCOL_H14.md`](docs/STAGE1_PROTOCOL_H14.md) (dev seeds 50–52; fresh held-out 741–745; 6 EXEC + 2 GEN splits; `dense_mlp`/`dense_gru`/`tiny_transformer` and memorizer baselines; unit-deletion/composition-off/conditioning ablations; robust median-of-trials/median-of-seeds timing survival rule; Amendment 1 reduced timed trials from 5 to 3 before any run; Amendment 2 disclosed a run-1 aggregation crash before any results file existed). Held-out results: [`docs/STAGE1_RESULTS_H14.md`](docs/STAGE1_RESULTS_H14.md), raw `results/h14_stage1_results.json`, dev `results/h14_stage1_dev.json`. **H14 passed all Stage 1A gates** (LCC 1.000 `dist_acc` on all 8 splits vs best dense 0.489 on seen and ≤0.001 on non-seen; anti-memorization margins +0.983 to +1.000; renaming invariance pass; all three ablations pass; generation `validity_rate` 0.966/0.967) **but was killed at Stage 1B** (`killed_stage1_resource_failed`): on 7 of 8 splits the pre-registered robust inference-wall ratio versus `dense_mlp` was 1.41–2.11× (limit 1.10×), despite training wall ratios ~0.006×, model bytes 176 vs 44,416, and ~11× lower peak RSS. Only `seen_graphs` (comparator `dense_gru`) passed survival. The strict 80% gate failed in all 8 splits (inference wall/CPU above target, `training_examples` 400× and `training_data_bytes` ~4.6–4.7× above target, energy unmeasured). No Stage 2, scaling, language/backend, or frontier work follows; CausalWorld is a narrow synthetic domain and no novelty, creativity, or frontier claim is made.

```powershell
python experiments/run_resource_profile.py   # R0 calibration of existing E6 baselines
python experiments/run_h08_rhem.py           # H08 RHEM Stage 1 screen (fresh held-out 711-715)
```

## Latest fairness result — E4 (held-out seeds, n = 5)

Task: predict the next sparse 8-of-128 event pattern from a noisy cue in a random 24-state cycle with 15% random jumps and 16%/2.4% cue drop/add noise. Models have ~16.5k parameters. Local η and dense Adam lr were selected on development seeds 0–2, then evaluated on held-out seeds 101–105.

| Model | Training | Test F1 | Exact pattern accuracy | Test BCE | Train wall time |
|---|---|---|---|---|---|
| PG-PAN local, selected θ=0.05, η=0.01 | 1 online pass | 0.8610 ± 0.0053 | 0.8364 ± 0.0035 | 0.0908 | 2.2 s |
| PG-PAN local, primary θ=0.05, η=0.05 | 1 online pass | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 | 2.0 s |
| Dense linear, tuned one-pass Adam (lr=0.035) | 1 epoch (25k examples) | 0.8604 ± 0.0053 | 0.8341 ± 0.0045 | 0.0809 | 0.13 s |
| Dense MLP-64, tuned one-pass Adam (lr=0.035) | 1 epoch (25k examples) | 0.8612 ± 0.0059 | 0.8401 ± 0.0041 | 0.0783 | 0.17 s |

What this shows, including the negative result:

- **No accuracy or calibration advantage.** Tuned one-pass dense baselines match or slightly beat PG-PAN on F1 and exact pattern accuracy and clearly beat it on BCE (0.078–0.081 vs 0.090–0.091). The selected gated local learner is not statistically distinguishable from one-pass MLP on F1 (paired difference −0.00014, p=0.61) and is worse on pattern accuracy (p=0.060) and BCE (p<1e-5).
- **No wall-clock advantage.** Dense one-pass training took 0.13–0.17 s vs 2.0–2.2 s for the local learner (~12–16× faster). At matched ~1.9 s wall time, dense baselines trained for 10–14 epochs and reached F1 0.8605/0.8612, above the primary local learner (p=0.019 / 0.0094).
- **What survives as a mechanism observation.** A one-pass local rule without backprop reaches roughly the same accuracy plateau on this task. Residual gating cuts edge writes relative to the *ungated local learner* (3.27× at selected θ=0.05, η=0.01; 4.62× at primary θ=0.05, η=0.05) and reopens after an unannounced rule switch, recovering to 90% of pre-switch F1 in 1,000 steps vs 1,500 ungated (E2), with ~5× fewer writes post-switch.
- **Write accounting is comparator-dependent.** Dense minibatch Adam (batch 256, 98 optimizer steps) performs ~1.62M parameter-value writes per pass (~4.85M with moment buffers), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. The gate's write saving is internal to per-sample local learning, not a demonstrated advantage over minibatch Adam.
- **Counted MACs overstate practical efficiency.** Matched to ~30.7M counted training MACs, dense baselines see only ~625 examples and underfit badly (F1 0.49 linear / 0.10 MLP) but still run in 0.04–0.05 s. The sparse counter excludes local output evaluation, sigmoid/update and Python overhead, and ignores dense batch throughput.

The earlier Cycle 0 comparison against 20-epoch dense baselines (PG-PAN F1 0.8595 vs MLP 0.8610; 13.3× counted forward-MAC reduction) is preserved in [docs/RESULTS.md](docs/RESULTS.md) for reproducibility, but it is not evidence of sample or practical efficiency. E4 supersedes that interpretation.

## Latest stress result — E5 (held-out seeds 301–305, n = 5)

Four pre-declared stress tests: capacity/load sweep at D=128, five abrupt rule switches per stream, gradual A→B drift, and a non-additive XOR control.

- **Capacity/load:** gated local matches one-pass dense linear on F1 across all `(K, active bits)` settings; no accuracy advantage. At K=96 all linear one-pass learners drop to PA ≈0.48 vs Bayes ≈0.85. The gate's write cut vs ungated local shrinks from 3.27× (24 states, 8 active) to 1.58× (24 states, 32 active) and 2.01× at K=96.
- **Five abrupt switches (20 switches total):** all learners recover. Gated local at θ=0.10 recovers in 1,000 steps on average vs 1,450 ungated, has higher first post-switch F1 (0.323 vs 0.206), lower error spike (1.60× vs 2.62× pre-switch), and makes 6.63× fewer edge updates over the 50k stream (θ=0.05: 4.54×).
- **Gradual drift:** all thresholds follow the same accuracy trajectory (pre 0.860, ramp min ≈0.47, post 0.859). The gate cuts writes (4.58–6.73× pre-drift) and lowers peak error overshoot (1.40–1.58× vs 1.84×) but does not improve accuracy.
- **XOR negative control:** local and dense linear models stay at chance (50.2% per-bit accuracy, BCE 0.69–0.72); dense MLP-64 reaches 100%. The single-layer linear predictor cannot represent non-additive interactions.

**E5 conclusion:** the gate's write-saving and switch-recovery behavior is robust relative to *ungated local learning* on additive sparse streams. It remains uncompetitive with tuned dense backpropagation and fails non-additive tasks.

## Final bounded test — E6 natural eventized task (held-out seeds 601–605, n = 5)

**Task:** scikit-learn's bundled UCI handwritten digits (1,797 8×8 images). Each image is eventized by firing its 16 highest-intensity pixels as a sparse 16-of-128 input; targets are fixed 8-of-128 sparse class codes (10 digit classes). Stratified 75/25 train/test split per seed; dev seeds 0–2 selected local `η=0.05, θ=0.05` and dense Adam `batch=8, lr=0.03`.

| Model (one pass, ~16.5k params) | Test F1 | Exact pattern acc. | Test BCE | Train wall |
|---|---|---|---|---|
| PG-PAN local | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.145 s |
| Dense linear, tuned | 0.8571 ± 0.0097 | 0.6018 ± 0.0258 | 0.0575 ± 0.0021 | 0.147 s |
| Dense MLP-64, tuned | 0.8811 ± 0.0215 | 0.7427 ± 0.0325 | 0.0432 ± 0.0051 | 0.206 s |

- **Negative result.** Tuned dense MLP-64 is significantly better than PG-PAN on F1 (paired p=0.010), exact pattern accuracy (p=0.00013), and BCE (p=3e-5); dense linear matches or slightly exceeds local on all three (p=0.30 / 0.098 / <1e-5 for local-minus-dense). Local has no wall-clock advantage (0.145 s vs 0.147–0.206 s).
- **Matched budgets.** Matching local's 2.76M counted forward MACs leaves dense baselines only 56 examples (F1 0.38 linear / 0.23 MLP, 0.007–0.010 s). Matching local's ~0.145 s wall time lets dense linear see 1,315/1,347 examples (F1 0.857, PA 0.604) and dense MLP-64 see 945 examples (F1 0.840, PA 0.635, BCE 0.056), again showing no local win.
- **Protocol amendments.** Early E6 variants that under-trained dense baselines (fixed batch 256) or used epoch-only wall matching are preserved in `results/e6_v1_fixed_batch256_results.json` and `results/e6_v2_batch_tuned_results.json`; final results use fresh held-out seeds 601–605. See [docs/RESULTS.md](docs/RESULTS.md).

**Overall decision after E6:** the bounded falsification cycle did not find a robust advantage over tuned dense baselines. PG-PAN is retained as a transparent mechanism study (one-pass local learning plateau; gate cuts local writes and speeds recovery vs ungated local learning), not advanced as a scaling architecture or backprop replacement. The research program pivots to the next hypotheses (H05/H07) per [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/ASSESSMENT.md](docs/ASSESSMENT.md).

## Repository map

```
src/freefall_origin/      Generator, PG-PAN learner, dense baselines, metrics, resource harness
experiments/              E1–E6 + R0 calibration scripts and table generator
results/                  Raw JSON outputs + generated tables.md + r0_resource_profile.json
docs/                     Architecture, math, protocol, results, limitations, assessment, Cycle 3 plan
tests/                    Fast smoke tests
```

## Reproduce

Requires Python ≥3.10 with `numpy`, `scipy`, `torch`, (for E6) `scikit-learn`, and (for R0 memory sampling) `psutil` (CPU is sufficient).

```powershell
python -m pip install -r requirements.txt
python tests/run_tests.py
python experiments/run_e1_prediction.py
python experiments/run_e2_switch.py
python experiments/run_e3_robustness.py
python experiments/run_e4_fairness.py
python experiments/run_e5_stress.py
python experiments/run_e6_natural.py
python experiments/summarize.py
python experiments/run_resource_profile.py
python experiments/run_h05_rvsee.py
python experiments/run_h07_prec.py
python experiments/run_fcll_stage0.py        # Cycle 6 Stage 0 dev sanity only (seeds 60-62)
python experiments/run_fcll_stage1.py dev    # Cycle 6 Stage 1 depth-coverage diagnostic on dev seeds
python experiments/run_fcll_stage2.py dev --workers 2   # Cycle 6 Stage 2 data-vs-steps scaling diagnostic on dev seeds
```

Total runtime on a laptop CPU is a few minutes. All seeds and hyperparameters are recorded in the scripts and in `results/*.json`.

## What is stable, experimental, or unvalidated

- **Stable:** data generator, metrics, PG-PAN learner, baseline scripts, stress-test generators, natural-task script, experiment outputs, and the E4–E6 negative findings in this repository.
- **Experimental:** the gate threshold rule and its write-saving/recovery effects relative to ungated local learning across synthetic shifts.
- **Not demonstrated:** an accuracy, sample-efficiency, wall-clock, write, energy, or hardware advantage over tuned dense backpropagation; non-additive composition, vision, language, speech, reinforcement learning, or any claim of general intelligence.
- **Open questions / next steps:** H08 RHEM survived Stage 1 narrowly but was **killed at Stage 2** on held-out seeds 721–725: RHEM-F passed capability parity in 7/8 pre-registered conditions (including clean scaling S0/S1/S2, bit-flip noise, 50% erasure, and T=8 irregular timing) but failed `noise_erase75_S0` (F1 0.6349 vs best dense baseline 0.6635), and the strict 80% gate failed in all 8 conditions on inference wall (ratios 0.46–0.87), parameters/model bytes (0.24–0.53), and quantized inference CPU; energy unmeasured. This is a negative result for the H08 path; no scaling or frontier claim follows. FFL v0.1 (`lang/`, [`docs/STAGE3_LANGUAGE_PLAN.md`](docs/STAGE3_LANGUAGE_PLAN.md)) remains an exploratory tool, not evidence of resource savings or a Stage 2 pass. Any future candidate must be pre-registered and must meet matched capability and the resource gate with real hardware/energy measurement before frontier language is used.

## Citation

```bibtex
@software{freefall_origin_pgpan_2026,
  title  = {FreeFall Origin: PG-PAN Minimal Prototype},
  author = {{FreeFall Origin contributors}},
  year   = {2026},
  note   = {Open research prototype, version 0.4.0},
  url    = {https://github.com/freefall-origin/freefall-origin}
}
```

The public repository is live at https://github.com/freefall-origin/freefall-origin (organization: `freefall-origin`).

## Contributing and governance

Start with [CONTRIBUTING.md](CONTRIBUTING.md). We welcome falsification attempts, replications, theory, and alternative-mechanism issues. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [ROADMAP.md](docs/ROADMAP.md).

**FreeFall Origin — Open Research. Fundamental Innovation. Reproducible Intelligence.**
