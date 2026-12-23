# Experiment protocols and results

All experiments are CPU-only and deterministic given seeds. E1–E5 use synthetic sparse event streams; E6 adds one natural eventized task (scikit-learn 8×8 handwritten digits). R0 (Cycle 3 Stage 0) calibrates the resource-complete harness on the E6 baseline models. Stage 1 H05/H07 screens (`docs/STAGE1_PROTOCOL.md`, held-out 701–705) were both killed; the new H08 RHEM screen (`docs/STAGE1_PROTOCOL_H08.md`, fresh held-out 711–715) survived the Stage 1 rule as a narrow synthetic mechanism signal (F1/PA 1.000 vs codebook-aware MLP-64 0.9749; 12,288 bytes; 0 training scenes; 1.636 µs/sample) while still failing the strict 80% gate on inference/model-size axes; see `docs/STAGE1_RESULTS.md`. Stage 2 RHEM-F (`docs/STAGE2_PROTOCOL_H08.md`, fresh held-out 721–725, 8 conditions) was run and **killed** (`killed_stage2_capability_parity_failed`): parity passed 7/8 but failed `noise_erase75_S0` (F1 0.6349 vs best dense baseline 0.6635), and the strict 80% gate failed in all 8 conditions; see `docs/STAGE2_RESULTS.md`. Exploratory Stage 3 language prototype FFL v0.1 (`lang/`, `docs/STAGE3_LANGUAGE_PLAN.md`) is dev-validated bit-identical to RHEM-F but remains tooling only, with no performance claim and no Stage 2 survival. Cycle 4 H13 GCPC Stage 1 (`docs/STAGE1_PROTOCOL_H13.md`, held-out 731–735) passed all Stage 1A capability/anti-memorization/ablation/novelty gates on the synthetic RuleWorld task (GCPC 1.000 execution accuracy on all 7 splits vs best dense 0.056–0.951; 1.000 valid novel generation on both generation splits vs best dense 0.074), but was **killed at Stage 1B** (`killed_stage1_resource_failed`): `unseen_pairs` mean inference wall ratio 1.246 > 1.10 (one host-timing outlier; four seeds ~1.14 µs vs dense 2.3–2.8 µs); strict 80% gate failed all 9 splits; see `docs/STAGE1_RESULTS_H13.md`. No H13 survival, Stage 2, or frontier claim follows. Code lives in `experiments/`; raw outputs and generated tables live in `results/`.

## R0 — Resource-harness calibration (Cycle 3 Stage 0, 2026-12-22)

`experiments/run_resource_profile.py` profiles the existing E6 models on held-out seeds 601–605 with the E6 dev-selected settings (`eta=0.05, theta=0.05`; dense batch 8, lr 0.03, one epoch, 2 threads). Each model × seed runs in an isolated child process; after an unmeasured warm-up, training and inference are measured in three repeated trials (median reported) with wall time, CPU time, and 5 ms RSS sampling. Energy is not instrumented. Raw output: `results/r0_resource_profile.json`. This is harness calibration only — not a new architecture test and not evidence toward the 80% target (`docs/CYCLE3_PLAN.md`).

| Model | Test F1 | Exact PA | Test BCE | Train wall s (mean ± sd; median) | Train CPU s | Peak RSS MB | Infer µs/sample |
|---|---|---|---|---|---|---|---|
| PG-PAN local | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.177 ± 0.041; 0.167 | 0.169 | 167.3 | 20.6 |
| Dense linear, tuned one-pass | 0.8571 ± 0.0097 | 0.6018 ± 0.0258 | 0.0575 ± 0.0021 | 0.194 ± 0.038; 0.186 | 0.375 | 577.2 | 3.0 |
| Dense MLP-64, tuned one-pass | 0.8811 ± 0.0215 | 0.7427 ± 0.0325 | 0.0432 ± 0.0051 | 0.265 ± 0.034; 0.280 | 0.525 | 577.3 | 3.2 |

**Calibration findings (descriptive, not a new capability result):**

- Capability numbers reproduce E6 on the same seeds. R0 confirms the harness records capability, physical timing/memory, logical counters, unmeasured reasons, and gate diagnostics.
- The existing PG-PAN local model is far from the 80% gate versus dense MLP-64: mean ratios were training wall 0.67, training CPU 0.32, parameters/model bytes 0.996, training examples/data 1.0, logical forward MACs 0.125, logical update writes 0.313, while inference wall per sample was **6.3× slower** (20.6 vs 3.2 µs). Energy was unmeasured, so the gate would be at best `incomplete` (and fails capability parity and several resource axes anyway).
- Absolute peak RSS (167 MB local vs 577 MB dense) is dominated by loaded runtime/import footprints (NumPy/SciPy/scikit-learn vs PyTorch), not by the training algorithm: training RSS deltas were 0.14–0.28 MB and model bytes were ~66 kB for all three. The harness records both absolute process memory and delta/model bytes; stack comparisons must state this confound.
- The laptop is a shared host and wall time varies with load; R0 is not a wall-time verdict. Timing protocol uses isolated children, warm-up, repeated trials, medians, and raw spreads; a final gate PASS requires a quiet/dedicated environment and energy measurement.
- Logical counters differ as expected: local 2.76M active-input forward MACs and 0.878M edge+gate writes vs dense 22.07M forward MACs and 2.79–2.80M parameter writes per pass. These are self-reported and not physically equivalent across stacks (E4/E6).

## Shared generator

- `K=24` latent states, `D=128` event units, `s=8` active bits per codeword.
- Cue noise: each active bit dropped with `p_drop=0.16`; each inactive bit added with `p_add=0.024`.
- Transition: with probability `p_jump=0.15` the next state is uniform; otherwise it follows a random single-cycle successor map.
- Target: clean sparse codeword of the next state.
- E1: 25,000 training steps, 5,000 test steps; seeds 101–105.
- E2: 15,000 steps under mapping A, then 15,000 steps under a new random mapping B; seeds 201–205; 500-step evaluation blocks.
- E3: models trained on the E1 stream and evaluated on fresh 3,000-step streams with corruption probabilities scaled by {0, 0.5, 1, 1.5, 2, 2.5}; seeds 101–105.
- E4 (fairness): held-out seeds 101–105 on the E1 task. Local learning rate {0.01, 0.02, 0.05, 0.1} (for θ∈{0, 0.05}) and dense Adam one-pass learning rate {0.002, 0.01, 0.035, 0.1} are selected on development seeds 0–2 only. Dense baselines are then compared one-pass at tuned lr, as 20-epoch learning curves, under a matched training-MAC budget, and at matched CPU wall time.

A pilot grid on development seeds (0–2) selected learning rate `eta=0.05` and thresholds `theta in {0, 0.03, 0.05, 0.08, 0.10}`. The reported seeds were not used for hyperparameter selection. Because the ablation grid is broad and the prototype is small, the primary confirmatory comparison is the pre-specified operating point `theta=0.05` against the dense MLP-64 and the ungated local learner. E4 later tests sensitivity to the local learning rate and fairness against tuned one-pass dense baselines; its negative outcome supersedes any efficiency reading of E1 alone.

## Models

- **PG-PAN local:** one online pass, event-sparse forward gather, error-gated logistic delta updates. No backprop, no momentum, no replay.
- **Dense linear baseline:** 128→128 linear layer trained with Adam (lr 2e-3, batch 256) for 20 epochs of binary cross-entropy. E4 adds a tuned one-pass variant (lr 0.035, one epoch = 25,000 examples).
- **Dense MLP-64 baseline:** 128→64 ReLU→128, same optimizer and schedule, 16,576 parameters. E4 adds the tuned one-pass variant (lr 0.035, one epoch).
- **Bayes reference:** exact posterior predictive state under the known generator; not a learned model.
- Parameters are approximately matched: PG-PAN 16,512; dense linear 16,512; MLP-64 16,576.

## Metrics

- **F1:** micro-F1 over the top-8 predicted bits versus the 8 target bits.
- **Exact pattern accuracy:** fraction of examples where all top-8 predicted bits match the target exactly.
- **BCE:** binary cross-entropy of predicted probabilities (calibration-sensitive).
- **Edge updates:** number of `(output row, active input column)` weight writes during training.
- **Forward MACs:** count of active input bits × D, instrumented in the sparse learner; compared with `D^2` per sample for a dense layer.
- **Wall time:** single-process CPU time measured around training loops on the test machine; small-scale Python overhead means wall time is not proportional to MAC counts.

## Results

### E1 — Sparse event-transition prediction (mean ± SD, n=5)

| Model | Test F1 | Test pattern acc. | Test BCE | Weight-edge updates (train) | Write reduction vs ungated | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local, theta=0.0 | 0.8591 ± 0.0049 | 0.8267 ± 0.0062 | 0.0793 ± 0.0025 | 30.71M | 1.00x | 4.96 |
| PG-PAN local, theta=0.03 | 0.8596 ± 0.0048 | 0.8286 ± 0.0060 | 0.0840 ± 0.0022 | 8.70M | 3.53x | 5.13 |
| PG-PAN local, theta=0.05 | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 ± 0.0021 | 6.64M | 4.62x | 5.04 |
| PG-PAN local, theta=0.08 | 0.8595 ± 0.0048 | 0.8282 ± 0.0065 | 0.1005 ± 0.0021 | 5.17M | 5.95x | 4.27 |
| PG-PAN local, theta=0.10 | 0.8594 ± 0.0048 | 0.8275 ± 0.0064 | 0.1088 ± 0.0021 | 4.58M | 6.71x | 4.72 |
| Dense linear, Adam 20 epochs | 0.8605 ± 0.0052 | 0.8348 ± 0.0042 | 0.0804 ± 0.0024 | dense | dense | 6.21 |
| Dense MLP-64, Adam 20 epochs | 0.8610 ± 0.0053 | 0.8388 ± 0.0037 | 0.0767 ± 0.0027 | dense | dense | 7.79 |
| Exact Bayes reference | 0.8639 ± 0.0064 | 0.8545 ± 0.0058 | — | — | — | — |

**Paired differences at theta=0.05 (n=5 held-out seeds):**

- PG-PAN − MLP-64: F1 = −0.0015 (paired t-test p = 0.012); pattern accuracy = −0.0103 (p = 0.017). The local learner is statistically slightly worse; the effect is small in absolute terms but not zero.
- PG-PAN − dense linear: F1 = −0.0009 (p = 0.006); pattern accuracy = −0.0064 (p = 0.008).
- Algorithmic operations: active-input forward MACs average 30.71M vs 409.60M dense-equivalent, a **13.34× reduction**. Edge writes at theta=0.05 average 6.64M vs 409.60M dense-equivalent and 30.71M ungated local (**61.7×** and **4.62×** reductions respectively).
- BCE worsens monotonically with theta (0.0793 → 0.1088), showing a real calibration cost of the dead zone even when top-k F1 is flat.

### E2 — Unannounced transition-rule switch

The gate opens transiently when the rule changes and the learner adapts at least as fast as the ungated local learner.

| Gate theta | Pre-switch F1 | Post-switch steady F1 | Steps to 90% pre F1 | Write reduction pre / post vs ungated | Peak mean abs error / pre |
|---|---|---|---|---|---|
| 0.0 | 0.8551 ± 0.0017 | 0.8589 ± 0.0032 | 1500 | 1.00x / 1.00x | 2.19x |
| 0.05 | 0.8554 ± 0.0018 | 0.8593 ± 0.0032 | 1000 | 4.31x / 5.05x | 1.76x |
| 0.10 | 0.8556 ± 0.0018 | 0.8591 ± 0.0032 | 1000 | 6.30x / 7.24x | 1.49x |

Interpretation: after the hidden rule change, error rows increase transiently and the learner recovers within one 500-step block boundary beyond the switch (reported recovery resolution is 500 steps). Gated learners reached the 90%-of-pre criterion one block sooner than ungated in all five seeds. This is evidence for the intended stability-plasticity behavior on this controlled task, not a general continual-learning guarantee.

### E3 — Generalization across corruption levels

Mean pattern accuracy over 5 seeds; models trained only at corruption multiplier 1.0:

| Corruption multiplier | F1 theta=0 | F1 theta=0.05 | Pattern acc theta=0 | Pattern acc theta=0.05 | Pattern acc theta=0.10 | Bayes pattern acc |
|---|---|---|---|---|---|---|
| 0.0 | 0.8687 | 0.8687 | 0.8594 | 0.8594 | 0.8594 | 0.8594 |
| 0.5 | 0.8677 | 0.8677 | 0.8576 | 0.8577 | 0.8577 | 0.8593 |
| 1.0 | 0.8651 | 0.8654 | 0.8313 | 0.8322 | 0.8313 | 0.8611 |
| 1.5 | 0.8394 | 0.8413 | 0.7405 | 0.7449 | 0.7427 | 0.8527 |
| 2.0 | 0.7939 | 0.7988 | 0.5885 | 0.5963 | 0.5945 | 0.8421 |
| 2.5 | 0.7079 | 0.7189 | 0.4012 | 0.4131 | 0.4101 | 0.7973 |

The gated learner is slightly better than ungated under higher corruption but degrades substantially faster than the Bayes reference. Generalization is limited to unseen noise realizations and corruption levels from the same generator; no claim is made about compositional or cross-domain generalization.

### E4 — Fairness: tuned one-pass baselines, compute matching, and wall-time matching

Protocol: local learning rate and dense Adam learning rate were selected on development seeds 0–2 by mean dev F1 (tie-break lower dev BCE). Selected values: local η=0.01 for both θ=0 and θ=0.05; dense linear and MLP-64 lr=0.035. Held-out seeds 101–105 use the same generator streams as E1. The primary local arm (θ=0.05, η=0.05) reproduces the E1 row exactly. The selected local arm is θ=0.05, η=0.01; the untuned-η comparison is shown for continuity.

**Tuned one-pass and 20-epoch comparisons (mean ± SD, n=5):**

| Model | Schedule | Test F1 | Test pattern acc. | Test BCE | Edge updates (train) | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local, selected θ=0, η=0.01 | 1 pass | 0.8609 ± 0.0053 | 0.8359 ± 0.0029 | 0.0784 ± 0.0023 | 30.71M | 2.46 |
| PG-PAN local, selected θ=0.05, η=0.01 | 1 pass | 0.8610 ± 0.0053 | 0.8364 ± 0.0035 | 0.0908 ± 0.0020 | 9.40M | 2.15 |
| PG-PAN local, primary θ=0.05, η=0.05 | 1 pass | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 ± 0.0021 | 6.64M | 1.97 |
| Dense linear, tuned one-pass lr=0.035 | 1 epoch | 0.8604 ± 0.0053 | 0.8341 ± 0.0045 | 0.0809 ± 0.0025 | dense | 0.13 |
| Dense MLP-64, tuned one-pass lr=0.035 | 1 epoch | 0.8612 ± 0.0059 | 0.8401 ± 0.0041 | 0.0783 ± 0.0028 | dense | 0.17 |
| Dense linear, lr=2e-3, 20 epochs | 20 epochs | 0.8605 ± 0.0052 | 0.8348 ± 0.0042 | 0.0804 ± 0.0024 | dense | 2.78 |
| Dense MLP-64, lr=2e-3, 20 epochs | 20 epochs | 0.8610 ± 0.0053 | 0.8388 ± 0.0037 | 0.0767 ± 0.0027 | dense | 3.65 |

**Matched-budget comparisons (n=5):**

| Model | Matched training budget | Test F1 | Wall to matched point s |
|---|---|---|---|
| PG-PAN local, primary θ=0.05 | 25,000 samples; 30.71M counted forward MACs | 0.8595 | 1.97 |
| Dense linear, compute-matched (lr=0.035) | ~625 samples (30.70M training MACs) | 0.494 ± 0.019 | 0.04 |
| Dense MLP-64, compute-matched (lr=0.035) | ~625 samples (30.70M training MACs) | 0.103 ± 0.019 | 0.05 |
| Dense linear, wall-time-matched | 13.6 epochs at 1.91 s | 0.8605 | 1.91 |
| Dense MLP-64, wall-time-matched | 10.0 epochs at 1.85 s | 0.8612 | 1.85 |

Interpretation:

- **No sample-efficiency advantage.** With the dense Adam learning rate tuned on development seeds, a single pass of a dense linear or MLP-64 model matches or slightly exceeds PG-PAN. Selected local θ=0.05 (η=0.01) vs tuned one-pass linear: F1 +0.00064 (paired p=0.057), pattern accuracy −0.00232 (p=0.062). Selected local vs tuned one-pass MLP-64: F1 −0.00014 (p=0.614), pattern accuracy −0.00372 (p=0.060). The E1 claim that PG-PAN was "close to a 20-epoch dense baseline" did not survive a tuned one-pass baseline.
- **Calibration cost persists and is larger than the accuracy gap.** Selected gated local θ=0.05 has BCE 0.0908 vs 0.0809 (one-pass linear) and 0.0783 (one-pass MLP); paired local-minus-dense BCE differences are +0.0099 and +0.0125 (both p<1e-5). The gate also worsens BCE relative to ungated local at the same η (0.0908 vs 0.0784).
- **Tuning η helps accuracy but not calibration.** Lowering η from 0.05 to 0.01 raises selected gated local F1 from 0.8595 to 0.8610 and pattern accuracy from 0.8284 to 0.8364, but increases edge writes from 6.64M to 9.40M and leaves BCE worse than dense baselines and worse than ungated local at η=0.01.
- **No wall-clock advantage.** In the same run, tuned one-pass dense baselines train in 0.13–0.17 s vs 2.0–2.5 s for the local learner (~12–16× slower locally). At matched ~1.9 s wall time, dense baselines have completed 10–14 epochs and reach F1 0.8605/0.8612, statistically above the primary local learner (paired p=0.019 and 0.0094). E1 wall times varied with machine load across runs; the direction of the E4 timing gap is much larger than run noise.
- **MAC matching does not rescue the efficiency case.** When dense training is given only the same counted forward-MAC budget (~625 examples, three minibatch steps), it badly underfits (F1 0.49 linear, 0.10 MLP), while taking 0.04–0.05 s wall time. This shows the counted MACs are not a good proxy for practical compute in this tiny model: PyTorch batch execution is far more efficient per FLOP than the per-sample NumPy loop, and the local counter excludes its own output evaluation, sigmoid/update overhead, and Python loop cost.
- **Write accounting is comparator-dependent.** Against ungated local updates, the gate reduces edge writes 3.27× at selected θ=0.05, η=0.01 and 4.62× at primary θ=0.05, η=0.05. But a dense one-pass minibatch Adam baseline (batch 256, 98 steps) writes 1.62M parameter values per pass (4.85M including both Adam moments), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. A "write advantage over dense training" is therefore not established; it holds only against ungated local/per-sample dense updates.

**E4 conclusion:** the only robust remaining effects are (i) one-pass local learning without backprop reaches roughly the same accuracy plateau as tuned dense Adam on this synthetic task, (ii) residual gating reduces writes relative to the ungated local learner while slightly improving F1 and worsening calibration, and (iii) the gate reopens and speeds recovery after a rule switch (E2). No sample-efficiency, wall-time, practical-write, energy, or natural-task advantage over tuned dense baselines remains. A narrow mechanism study, not an efficiency architecture.

### E5 — Stress tests and negative controls

Protocol fixed before running held-out seeds 301–305:

- **Capacity/load sweep (D=128):** `(K, s)` in `(24,8)`, `(48,8)`, `(96,8)`, `(24,16)`, `(24,32)`; 25k train / 5k test. Local learner uses E4-selected `η=0.01`, `θ∈{0, 0.05}`; one-pass dense Adam uses `lr=0.035` (reused from E4, not retuned per config); exact Bayes predictor reported as a reference.
- **Multiple abrupt switches:** five random-cycle mappings of 10,000 steps each (50,000 total), block 500, `η=0.05`, `θ∈{0, 0.05, 0.10}`. Recovery = first post-switch 500-step block reaching 90% of the last 3,000-step pre-switch F1.
- **Gradual drift:** linear ramp from mapping A to B over steps 5,000–25,000 of a 30,000-step stream; same `η` and `θ`; 3,000-step blocks.
- **Non-additive negative control:** D=16 uniform bits, target `y_j = x_j XOR x_{j+1 mod 16}`; 30k train / 5k test; local `η=0.05`, `θ∈{0, 0.05}` vs 20-epoch dense linear and MLP-64 (`lr=0.01`).

**E5a — Capacity/load sweep (mean over n=5):**

| K / active bits | Bayes PA | Local θ=.05 F1 | Local PA | Local BCE | Linear F1 | MLP F1 | MLP PA | MLP BCE | Gate write cut vs ungated |
|---|---|---|---|---|---|---|---|---|---|
| 24 / 8 | 0.8545 | 0.8608 ± 0.0097 | 0.8360 | 0.0910 | 0.8602 | 0.8608 | 0.8395 | 0.0780 | 3.27× |
| 48 / 8 | 0.8524 | 0.8470 ± 0.0065 | 0.7645 | 0.0988 | 0.8459 | 0.8437 | 0.7584 | 0.0905 | 2.56× |
| 96 / 8 | 0.8471 | 0.7816 ± 0.0055 | 0.4782 | 0.1200 | 0.7820 | 0.6964 | 0.2321 | 0.1252 | 2.01× |
| 24 / 16 | 0.8572 | 0.8743 ± 0.0066 | 0.8456 | 0.1407 | 0.8740 | 0.8747 | 0.8513 | 0.1334 | 2.31× |
| 24 / 32 | 0.8567 | 0.8913 ± 0.0047 | 0.8289 | 0.2186 | 0.8911 | 0.8924 | 0.8555 | 0.2113 | 1.58× |

**E5b — Five abrupt switches per stream (4 switches × 5 seeds = 20):**

| Theta | Recovered | Mean recovery step | First post-block F1 | Last post F1 | Pre F1 | Total train edges | Edge cut vs ungated | Peak abs err/pre |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 20/20 | 1,450 | 0.206 | 0.859 | 0.863 | 61.4M | 1.00× | 2.62 |
| 0.05 | 20/20 | 1,075 | 0.270 | 0.860 | 0.863 | 13.5M | 4.54× | 1.95 |
| 0.10 | 20/20 | 1,000 | 0.323 | 0.860 | 0.863 | 9.3M | 6.63× | 1.60 |

**E5c — Gradual drift from mapping A to B (mean over n=5):**

| Theta | Pre F1 | Ramp mean F1 | Ramp min F1 | Post F1 | Peak abs err/pre | Edges/block pre / ramp / post | Pre-edge cut vs ungated |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.860 | 0.651 | 0.472 | 0.859 | 1.84 | 615k / 613k / 617k | 1.00× |
| 0.05 | 0.860 | 0.654 | 0.472 | 0.859 | 1.58 | 134k / 156k / 122k | 4.58× |
| 0.10 | 0.860 | 0.655 | 0.471 | 0.859 | 1.40 | 91k / 117k / 85k | 6.73× |

**E5d — Non-additive XOR negative control (mean over n=5):**

| Model | Per-bit accuracy | Exact pattern | BCE |
|---|---|---|---|
| PG-PAN local, θ=0.00 | 0.5015 ± 0.0055 | 0.0000 | 0.7239 |
| PG-PAN local, θ=0.05 | 0.5015 ± 0.0055 | 0.0000 | 0.7239 |
| Dense linear, 20 epochs | 0.5017 ± 0.0017 | 0.0000 | 0.6939 |
| Dense MLP-64, 20 epochs | 1.0000 ± 0.0000 | 1.0000 | 0.0001 |

Interpretation:

- **No accuracy advantage appears under load.** Gated local tracks dense one-pass linear almost exactly on F1 at every setting (paired differences are tiny). At K=96 both linear models degrade to F1 ≈0.78 and pattern accuracy ≈0.48, while the reused-lr one-pass MLP degrades further (F1 0.70, PA 0.23); the Bayes pattern accuracy is ~0.85. Because dense lr was not re-tuned per config, this does not establish a PG-PAN accuracy win over a properly tuned MLP at high load.
- **Gate write savings shrink with active load.** Relative to ungated local, writes fall 3.27× at the base setting, 2.01× at K=96, and only 1.58× at 24 active bits. At low load gated local has worse BCE than dense baselines; at K=96 BCE is similar (0.120 vs 0.125).
- **Multiple switches: recovery benefit and large write cut survive.** All learners recover after all 20 switches. The gate at θ=0.10 recovers in 1,000 steps on average vs 1,450 ungated, starts from a higher first post-switch F1 (0.323 vs 0.206), has a smaller error spike (1.60× vs 2.62× pre-switch), and makes 6.63× fewer edge updates over the full stream (θ=0.05: 4.54×, 1,075 steps).
- **Gradual drift: gate cuts writes and overshoot, not accuracy.** All θ values follow the same accuracy trajectory (pre 0.860, ramp mean ~0.65, ramp minimum ~0.47, post 0.859). The gate keeps write rates 3.2–6.7× below ungated while reducing peak error overshoot (1.40–1.58× vs 1.84×).
- **Non-additive control fails as expected.** Local learning and dense linear sit at chance (50% bit accuracy, BCE 0.69–0.72) because XOR is not linearly separable. A dense MLP-64 solves it perfectly (100%). PG-PAN's single-layer linear predictor cannot represent interactions; the gate does not change that.

**E5 verdict:** the narrow mechanism observation is robust on additive sparse-event streams: relative to *ungated local learning*, the residual gate cuts writes, reduces error overshoot, and speeds recovery across repeated abrupt switches and gradual drift. It still shows no accuracy or calibration advantage over tuned dense backpropagation, and it fails a basic non-additive task. E6 (natural eventized task) is the remaining bounded test before the pre-committed pivot decision.

### E6 — Natural eventized task: handwritten digits

Protocol (final v3, fixed before held-out seeds 601–605):

- **Natural data:** `sklearn.datasets.load_digits()` — the UCI handwritten-digits collection bundled with scikit-learn (1,797 8×8 grayscale images, labels 0–9). No third-party data files are redistributed in this repository.
- **Eventization (proxy):** per image, the 16 highest-intensity pixels fire as binary events in a 128-dimensional vector (first 64 dimensions are pixels, remaining 64 are zero). This converts static natural images into sparse pixel-event patterns; it is not a real event-camera dataset.
- **Target:** fixed random 8-of-128 sparse binary class code per digit (code seed 9001). Metrics are top-8 pattern F1, exact code/pattern accuracy, and BCE.
- **Splits:** stratified 75/25 train/test per seed (1,347 train / 450 test), training stream order shuffled. Dev seeds 0–2 selected local `η∈{0.01,0.02,0.05,0.1}`, `θ∈{0,0.05,0.1,0.2}` and dense Adam `batch∈{8,32,128,256}`, `lr∈{0.003,0.01,0.03,0.1}` for both linear and MLP-64. Selection: local `η=0.05, θ=0.05`; dense linear and MLP-64 both `batch=8, lr=0.03`. Held-out seeds 601–605 are report-only.
- **Models:** PG-PAN local 128×128 (16,512 parameters); dense linear 128→128 (16,512); dense MLP-64 128→64→128 (16,576). All see one pass over the same 1,347 training examples.

**E6a — Tuned one-pass comparison (mean ± SD, n=5):**

| Model | Params | Samples | Test F1 | Exact pattern acc. | Test BCE | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local (η=.05, θ=.05) | 16,512 | 1 pass (1,347) | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.145 |
| Dense linear, tuned one-pass (batch 8, lr .03) | 16,512 | 1 pass (1,347) | 0.8571 ± 0.0097 | 0.6018 ± 0.0258 | 0.0575 ± 0.0021 | 0.147 |
| Dense MLP-64, tuned one-pass (batch 8, lr .03) | 16,576 | 1 pass (1,347) | 0.8811 ± 0.0215 | 0.7427 ± 0.0325 | 0.0432 ± 0.0051 | 0.206 |

**E6b — Matched-budget comparisons (mean over n=5):**

| Model / budget | Params | Train samples | Test F1 | Exact pattern acc. | Test BCE | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local (full pass) | 16,512 | 1,347 | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.145 |
| Dense linear, compute-matched | 16,512 | 56 | 0.3778 ± 0.0315 | 0.0262 ± 0.0169 | 0.1929 ± 0.0017 | 0.007 |
| Dense MLP-64, compute-matched | 16,576 | 56 | 0.2276 ± 0.0144 | 0.0000 ± 0.0000 | 0.2332 ± 0.0167 | 0.010 |
| Dense linear, wall-matched | 16,512 | 1,315 | 0.8568 ± 0.0146 | 0.6036 ± 0.0242 | 0.0582 ± 0.0026 | 0.145 |
| Dense MLP-64, wall-matched | 16,576 | 945 | 0.8397 ± 0.0242 | 0.6351 ± 0.0408 | 0.0560 ± 0.0074 | 0.148 |

Protocol amendments (preserved): v1 fixed dense batch size at 256, which allowed only 6 optimizer steps per pass; dev seeds showed severe underfitting (dense F1 ≈0.27–0.47 vs local 0.85). Its held-out run (seeds 401–405) is saved in `results/e6_v1_fixed_batch256_results.json`. v2 tuned batch/lr on dev seeds but used epoch-checkpoint wall matching, which could not fit a full batch-8 epoch into the local wall time; its held-out run (seeds 501–505) is saved in `results/e6_v2_batch_tuned_results.json`. Final v3 uses fresh held-out seeds 601–605 and defines wall-matched dense training as the largest training prefix fitting the local wall time.

Interpretation:

- **No accuracy or calibration advantage on the natural task.** Tuned one-pass dense linear matches or slightly exceeds local on F1 (0.8571 vs 0.8519, paired p=0.30), exact pattern accuracy (0.6018 vs 0.5756, p=0.098), and BCE (0.0575 vs 0.0793, p<1e-5). Tuned one-pass dense MLP-64 is clearly better: F1 +0.0291 (p=0.010), pattern accuracy +0.1671 (p=0.00013), BCE −0.0361 (p=3e-5).
- **No wall-clock advantage.** Local one-pass training takes 0.145 s, essentially the same as tuned dense linear (0.147 s) and faster than dense MLP-64 (0.206 s, ~1.4×). The large dense wall cost relative to E4 came from using small batches (169 optimizer steps) to make one pass effective on a small dataset.
- **Compute matching is not practical compute.** Local counted forward MACs are 2.76M; the same counted budget gives dense models only 56 examples, yielding F1 0.38 (linear) / 0.23 (MLP) at 0.007–0.010 s. As in E4, the sparse MAC counter excludes output evaluation and Python overhead, and dense batching is far more efficient per FLOP.
- **Wall-matched results are mixed, not a local win.** With ~0.145 s, dense linear completes 1,315/1,347 examples and matches/beats local on all three metrics (F1 0.8568, PA 0.6036, BCE 0.0582). Dense MLP-64 completes 945 examples: F1 0.8397 is not significantly below local (p=0.23), while pattern accuracy (0.6351 vs 0.5756, p=0.032) and BCE (0.0560 vs 0.0793, p=0.001) are better.
- **Write accounting remains comparator-dependent.** Local makes 0.826M edge updates vs ~2.79M parameter-value writes for dense batch-8 Adam (169 steps × 16,512), but dense batch-256 Adam would make only ~99k parameter writes. Vectorized dense writes and per-sample gate writes are not equivalent units; no practical write advantage over tuned dense training is established.
- **Task limitations.** The eventization is a proxy applied to static 8×8 images, not real event-camera or sparse temporal data; the task has only 10 classes, 450 test examples per seed, and arbitrary sparse class codes. It is a small natural-data check, not a vision benchmark.

**E6 verdict:** on the bounded natural eventized task, PG-PAN shows no accuracy, calibration, or wall-clock advantage over tuned dense baselines; dense MLP-64 is significantly better on accuracy and calibration, and compute-matched dense underfitting reflects the known limits of the sparse MAC counter. Combined with E4 and E5, the pre-committed falsification gate is not passed: PG-PAN is not advanced as a scaling architecture or backprop alternative. The program pivots to the next hypotheses (H05/H07) per `ROADMAP.md` and vault `FINAL_ASSESSMENT.md`.

## Cycle 4 Stage 1 — H13 GCPC screen (2026-12-23; killed at Stage 1B)

Pre-registered protocol: `docs/STAGE1_PROTOCOL_H13.md`; full results: `docs/STAGE1_RESULTS_H13.md`; raw: `results/h13_stage1_results.json`; dev tuning: `results/h13_stage1_dev.json`.

- **Stage 1A (passed):** on RuleWorld execution, GCPC v0.1 scored 1.000 exact accuracy on all 7 splits (best dense: 0.951 seen primitives, 0.899 seen pairs, 0.411 unseen pairs, 0.092 triples, 0.204 length4, 0.056 length5, 0.407 renamed; best memorizer 0.285 max); on generation it achieved 1.000 validity and 1.000 novelty on both splits (best dense gen_mlp 0.074). Renaming invariance passed (1.000/1.000); unit deletion mean drop 0.873 (6/6 ops ≥0.10), no-growth drop 0.124, composition-off drop 0.920 all passed; novelty gates passed.
- **Stage 1B (failed):** `killed_stage1_resource_failed`. All splits but `unseen_pairs` passed the survival rule (no timing axis >1.10×, no memory/model/logical axis >1.00×, ≥1.5× reduction on a physical axis). `unseen_pairs` failed only inference wall: mean ratio 1.246 vs dense_mlp (candidate 3.142 µs/sample vs 2.522 µs; one seed-735 outlier 11.13 µs vs other four seeds 1.13–1.16 µs). Strict 80% gate failed in all 9 splits (energy unmeasured; `training_examples`/`training_data_bytes` = 1.00 by design; timing axes above 0.20 in several splits). No threshold change or rerun after held-out inspection.
- **Status:** H13 killed at Stage 1; no Stage 2/scaling/language/backend work; synthetic narrow-domain result, no novelty/creativity/frontier claim.

## Reproduce

```powershell
python experiments/run_e1_prediction.py
python experiments/run_e2_switch.py
python experiments/run_e3_robustness.py
python experiments/run_e4_fairness.py
python experiments/run_e5_stress.py
python experiments/run_e6_natural.py
python experiments/summarize.py
python tests/run_tests.py
```

`results/summary.json` contains every aggregate and paired test; `results/tables.md` is generated by `summarize.py`.
