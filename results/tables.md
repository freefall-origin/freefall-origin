# Result Tables (generated from JSON; do not edit by hand)

All values are mean ± sample standard deviation over n=5 held-out seeds.

## E1 — Sparse event-transition prediction (25k train, 5k test)

| Model | Test F1 | Test pattern acc. | Test BCE | Weight-edge updates (train) | Write reduction vs ungated | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local, theta=0.0 | 0.8591 ± 0.0049 | 0.8267 ± 0.0062 | 0.0793 ± 0.0025 | 30.71M | 1.00x | 4.96 |
| PG-PAN local, theta=0.03 | 0.8596 ± 0.0048 | 0.8286 ± 0.0060 | 0.0840 ± 0.0022 | 8.70M | 3.53x | 5.13 |
| PG-PAN local, theta=0.05 | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 ± 0.0021 | 6.64M | 4.62x | 5.04 |
| PG-PAN local, theta=0.08 | 0.8595 ± 0.0048 | 0.8282 ± 0.0065 | 0.1005 ± 0.0021 | 5.17M | 5.95x | 4.27 |
| PG-PAN local, theta=0.1 | 0.8594 ± 0.0048 | 0.8275 ± 0.0064 | 0.1088 ± 0.0021 | 4.58M | 6.71x | 4.72 |
| linear_adam (dense, backprop) | 0.8605 ± 0.0052 | 0.8348 ± 0.0042 | 0.0804 ± 0.0024 | dense | dense | 6.21 |
| mlp64_adam (dense, backprop) | 0.8610 ± 0.0053 | 0.8388 ± 0.0037 | 0.0767 ± 0.0027 | dense | dense | 7.79 |
| Bayes reference (known model) | 0.8639 ± 0.0064 | 0.8545 ± 0.0058 | — | — | — | — |

## E2 — Rule switch at step 15,000 (500-step blocks)

| Gate theta | Pre-switch F1 | Post-switch steady F1 | Steps to 90% pre F1 | Write reduction pre / post vs ungated | Peak mean |error| / pre |
|---|---|---|---|---|---|
| 0.0 | 0.8551 ± 0.0017 | 0.8589 ± 0.0032 | 1500 | 1.00x / 1.00x | 2.19x |
| 0.05 | 0.8554 ± 0.0018 | 0.8593 ± 0.0032 | 1000 | 4.31x / 5.05x | 1.76x |
| 0.1 | 0.8556 ± 0.0018 | 0.8591 ± 0.0032 | 1000 | 6.30x / 7.24x | 1.49x |

## E3 — Corruption generalization

| Corruption multiplier | F1 theta=0 | F1 theta=0.05 | Pattern acc theta=0 | Pattern acc theta=0.05 | Pattern acc theta=0.10 | Bayes pattern acc |
|---|---|---|---|---|---|---|
| 0.0 | 0.8687 | 0.8687 | 0.8594 | 0.8594 | 0.8594 | 0.8594 |
| 0.5 | 0.8677 | 0.8677 | 0.8576 | 0.8577 | 0.8577 | 0.8593 |
| 1.0 | 0.8651 | 0.8654 | 0.8313 | 0.8322 | 0.8313 | 0.8611 |
| 1.5 | 0.8394 | 0.8413 | 0.7405 | 0.7449 | 0.7427 | 0.8527 |
| 2.0 | 0.7939 | 0.7988 | 0.5885 | 0.5963 | 0.5945 | 0.8421 |
| 2.5 | 0.7079 | 0.7189 | 0.4012 | 0.4131 | 0.4101 | 0.7973 |

## E4 - Fairness, one-pass baselines, and matched budgets

### E4 — One-pass baselines and fairness checks (n=5 held-out seeds)

| Model | Schedule | Test F1 | Test pattern acc. | Test BCE | Weight-edge updates (train) | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local, theta=0 | eta=0.01 | 0.8609 ± 0.0053 | 0.8359 ± 0.0029 | 0.0784 ± 0.0023 | 30.71M | 2.46 |
| PG-PAN local, theta=0.05 | eta=0.01 | 0.8610 ± 0.0053 | 0.8364 ± 0.0035 | 0.0908 ± 0.0020 | 9.40M | 2.15 |
| PG-PAN local, primary theta=0.05, eta=0.05 | eta=0.05 | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 ± 0.0021 | 6.64M | 1.97 |
| Dense linear, 1 pass, tuned (lr=0.035) | 1 epoch | 0.8604 ± 0.0053 | 0.8341 ± 0.0045 | 0.0809 ± 0.0025 | dense | 0.13 |
| Dense MLP-64, 1 pass, tuned (lr=0.035) | 1 epoch | 0.8612 ± 0.0059 | 0.8401 ± 0.0041 | 0.0783 ± 0.0028 | dense | 0.17 |
| Dense linear, 20 epochs, lr=2e-3 | 20 epochs | 0.8605 ± 0.0052 | 0.8348 ± 0.0042 | 0.0804 ± 0.0024 | dense | 2.78 |
| Dense MLP-64, 20 epochs, lr=2e-3 | 20 epochs | 0.8610 ± 0.0053 | 0.8388 ± 0.0037 | 0.0767 ± 0.0027 | dense | 3.65 |

### E4 — Compute- and wall-time-matched comparisons

| Model | Matched samples/epoch | Matched training MACs | Test F1 | Wall to matched point s |
|---|---|---|---|---|
| PG-PAN local, primary theta=0.05 | 25,000 (1 pass) | 30.71M forward | 0.8595 | 1.97 |
| Dense linear, compute-matched (lr=0.035) | 625 | 30.70M | 0.4942 ± 0.0192 | 0.04 |
| Dense MLP-64, compute-matched (lr=0.035) | 625 | 30.70M | 0.1027 ± 0.0187 | 0.05 |
| Dense linear, wall-matched | 13.6 | 1.91 | 0.8605 ± 0.0053 | 0.8605 |
| Dense MLP-64, wall-matched | 10.0 | 1.85 | 0.8612 ± 0.0056 | 0.8610 |

## E5 - Stress tests and negative controls

### E5a - Capacity/load sweep (mean over n=5)

| K / active bits | Bayes PA | Local .05 F1 | Local .05 PA | Local .05 BCE | Linear F1 | MLP F1 | MLP PA | MLP BCE | Gate write cut vs ungated |
|---|---|---|---|---|---|---|---|---|---|
| 24/8 | 0.8545 | 0.8608 +/- 0.0097 | 0.8360 | 0.0910 | 0.8602 | 0.8608 | 0.8395 | 0.0780 | 3.27x |
| 48/8 | 0.8524 | 0.8470 +/- 0.0065 | 0.7645 | 0.0988 | 0.8459 | 0.8437 | 0.7584 | 0.0905 | 2.56x |
| 96/8 | 0.8471 | 0.7816 +/- 0.0055 | 0.4782 | 0.1200 | 0.7820 | 0.6964 | 0.2321 | 0.1252 | 2.01x |
| 24/16 | 0.8572 | 0.8743 +/- 0.0066 | 0.8456 | 0.1407 | 0.8740 | 0.8747 | 0.8513 | 0.1334 | 2.31x |
| 24/32 | 0.8567 | 0.8913 +/- 0.0047 | 0.8289 | 0.2186 | 0.8911 | 0.8924 | 0.8555 | 0.2113 | 1.58x |

### E5b - Five abrupt switches per stream (4 switches x 5 seeds = 20)

| Theta | Recovered | Mean recovery step | First post-block F1 | Last post F1 | Pre F1 | Total train edges | Edge cut vs ungated | Peak abs err/pre |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 20/20 | 1450 | 0.206 | 0.859 | 0.863 | 61.4M | 1.00x | 2.62 |
| 0.05 | 20/20 | 1075 | 0.270 | 0.860 | 0.863 | 13.5M | 4.57x | 1.95 |
| 0.1 | 20/20 | 1000 | 0.323 | 0.860 | 0.863 | 9.3M | 6.57x | 1.60 |

### E5c - Gradual drift from mapping A to B (3,000-step blocks)

| Theta | Pre F1 | Ramp mean F1 | Ramp min F1 | Post F1 | Peak abs err/pre | Edges/block pre / ramp / post | Pre-edge cut vs ungated |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.860 | 0.651 | 0.472 | 0.859 | 1.84 | 615k / 613k / 617k | 1.00x |
| 0.05 | 0.860 | 0.654 | 0.472 | 0.859 | 1.58 | 134k / 156k / 122k | 4.58x |
| 0.1 | 0.860 | 0.655 | 0.471 | 0.859 | 1.40 | 91k / 117k / 85k | 6.73x |

### E5d - Non-additive XOR negative control

| Model | Per-bit accuracy | Exact pattern | BCE |
|---|---|---|---|
| PG-PAN local theta=0.0 | 0.5015 +/- 0.0055 | 0.0000 | 0.7239 |
| PG-PAN local theta=0.05 | 0.5015 +/- 0.0055 | 0.0000 | 0.7239 |
| Dense linear, 20 epochs | 0.5017 +/- 0.0017 | 0.0000 | 0.6939 |
| Dense MLP-64, 20 epochs | 1.0000 +/- 0.0000 | 1.0000 | 0.0001 |

## E6 - Natural eventized handwritten digits

### E6 - Natural eventized handwritten digits (n=5 held-out seeds 601-605)

| Model | Params | Samples | Test F1 | Exact pattern acc. | Test BCE | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local (selected eta=.05, theta=.05) | 16,512 | 1 pass (1,347) | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.145 |
| Dense linear, tuned one-pass (batch 8, lr .03) | 16,512 | 1 pass (1,347) | 0.8571 ± 0.0097 | 0.6018 ± 0.0258 | 0.0575 ± 0.0021 | 0.147 |
| Dense MLP-64, tuned one-pass (batch 8, lr .03) | 16,576 | 1 pass (1,347) | 0.8811 ± 0.0215 | 0.7427 ± 0.0325 | 0.0432 ± 0.0051 | 0.206 |

### E6 - Matched-budget comparisons

| Model / budget | Params | Train samples | Test F1 | Exact pattern acc. | Test BCE | Train wall s |
|---|---|---|---|---|---|---|
| PG-PAN local (full pass) | 16,512 | 1,347 | 0.8519 ± 0.0090 | 0.5756 ± 0.0089 | 0.0793 ± 0.0018 | 0.145 |
| Dense linear, compute-matched | 16,512 | 56 | 0.3778 ± 0.0315 | 0.0262 ± 0.0169 | 0.1929 ± 0.0017 | 0.007 |
| Dense MLP-64, compute-matched | 16,576 | 56 | 0.2276 ± 0.0144 | 0.0000 ± 0.0000 | 0.2332 ± 0.0167 | 0.010 |
| Dense linear, wall-matched | 16,512 | 1315 | 0.8568 ± 0.0146 | 0.6036 ± 0.0242 | 0.0582 ± 0.0026 | 0.145 |
| Dense MLP-64, wall-matched | 16,576 | 945 | 0.8397 ± 0.0242 | 0.6351 ± 0.0408 | 0.0560 ± 0.0074 | 0.148 |

