# Experiment protocols and results

All experiments are CPU-only, deterministic given seeds, and use synthetic sparse event streams. Code lives in `experiments/`; raw outputs and generated tables live in `results/`.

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

## Reproduce

```powershell
python experiments/run_e1_prediction.py
python experiments/run_e2_switch.py
python experiments/run_e3_robustness.py
python experiments/run_e4_fairness.py
python experiments/summarize.py
python tests/run_tests.py
```

`results/summary.json` contains every aggregate and paired test; `results/tables.md` is generated by `summarize.py`.
