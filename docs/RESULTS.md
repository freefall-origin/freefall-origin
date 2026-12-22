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

A pilot grid on development seeds (0–2) selected learning rate `eta=0.05` and thresholds `theta in {0, 0.03, 0.05, 0.08, 0.10}`. The reported seeds were not used for hyperparameter selection. Because the ablation grid is broad and the prototype is small, the primary confirmatory comparison is the pre-specified operating point `theta=0.05` against the dense MLP-64 and the ungated local learner.

## Models

- **PG-PAN local:** one online pass, event-sparse forward gather, error-gated logistic delta updates. No backprop, no momentum, no replay.
- **Dense linear baseline:** 128→128 linear layer trained with Adam (lr 2e-3, batch 256) for 20 epochs of binary cross-entropy.
- **Dense MLP-64 baseline:** 128→64 ReLU→128, same optimizer and schedule, 16,576 parameters.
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

## Reproduce

```powershell
python experiments/run_e1_prediction.py
python experiments/run_e2_switch.py
python experiments/run_e3_robustness.py
python experiments/summarize.py
python tests/run_tests.py
```

`results/summary.json` contains every aggregate and paired test; `results/tables.md` is generated by `summarize.py`.
