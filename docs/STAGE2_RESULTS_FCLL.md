# Cycle 6 Stage 2 - FCLL data-vs-steps scaling diagnostic: held-out results

**Protocol version:** `fcll-stage2-scaling-v1` (pre-registered in commit `2ffeb3691046e9b943dc4b09bba74c5b8099d694`; runner/code `b998157`)
**Run date:** 2026-12-24 (UTC)
**Status:** `heldout_registered_protocol_completed` - **both models: `data15_not_supported`**; all four non-base arms `not_supported` for both models
**Links:** [Protocol](STAGE2_PROTOCOL_FCLL.md) -> [Cycle 6 plan](CYCLE6_PLAN.md) -> [Stage 1 results](STAGE1_RESULTS_FCLL.md) -> [Stage 0 dev sanity](STAGE0_RESULTS_FCLL.md) -> [raw held-out](../results/fcll_stage2_results.json) -> [raw dev diagnostic](../results/fcll_stage2_dev.json)

---

## Verdict

**Primary (`tiny_transformer`, `data15`): `data15_not_supported`. Replication (`dense_mlp`, `data15`): `data15_not_supported`.** On fresh held-out seeds **771-775**, the primary joint arm `data15` (7,200 unique training examples, 8 epochs, 1,800 steps, depths 0-4) raised near-depth (3-4) exact accuracy over `base` (480 examples, 30 epochs, 450 steps) by **+0.150** for `tiny_transformer` (0.216 -> 0.366) and **+0.053** for `dense_mlp` (0.244 -> 0.297). Both are below the pre-registered `near_gain_min = 0.20`. `data15` near accuracy remained far below **0.80** (the near-mastery threshold) and depth-5 `extrap` accuracy remained far below **0.50** (0.213 Transformer / 0.203 MLP). All three pre-registered criteria failed for both models, so the label is `not_supported`.

The two single-factor controls were also `not_supported` for both models. Four times more optimizer steps at fixed data (`steps4`, 480 examples x 120 epochs, 1,800 steps) moved `tiny_transformer` near accuracy only 0.216 -> 0.244 (**+0.028**) and `dense_mlp` 0.244 -> 0.253 (**+0.009**), while driving `tiny_transformer` training exact accuracy to 0.987 (final train loss 0.018) with worse held-out loss: more steps on the same small training set did **not** improve near or depth-5 extrapolation. More unique data at the fixed 450-step / one-epoch budget (`data30_1ep`, 14,400 examples x 1 epoch) gave only **+0.031** (Transformer) / **+0.013** (MLP) near gain. The intermediate joint arm `data4` (1,920 examples x 30 epochs, 1,800 steps) gave **+0.125** (Transformer) / **+0.016** (MLP) near gain; `data15` gave the largest near gain for both models (+0.150 / +0.053) and the largest depth-5 extrapolation gain (+0.047 / +0.100), but no arm came close to the pre-registered thresholds.

Read narrowly: at these fixed architectures and optimizer settings, neither 4x more steps alone, nor more unique data alone at a short budget, nor jointly scaling unique data and steps was sufficient to close the depth-generalization gap of the conventional baselines. The dev diagnostic (seeds 60-62) showed the same qualitative ordering (largest near gain in `data15`, all arms `not_supported` for both models) and no threshold was changed after dev or held-out. No rerun was made after inspection. This is a negative/inconclusive scaling diagnostic on synthetic compositional commands: it is **not** evidence of fast/few-shot learning, parameter efficiency, broader capability, or novelty. Energy was not instrumented (`null`). No H15 hypothesis exists and no Stage 2 mechanism modification is selected from this result. H14 remains `killed_stage1_resource_failed` (no Stage 2), and H13/H08/H05/H07 remain killed.

## Execution and integrity

- **One official held-out run** completed all **50** isolated children (5 arms x 2 models x 5 seeds) in **836.8 s** wall on the Colab CPU runtime with `--workers 2`; output `results/fcll_stage2_results.json` (`mode=heldout`, `protocol_commit=2ffeb3691046e9b943dc4b09bba74c5b8099d694`, `status=heldout_registered_protocol_completed`).
- **Seeds:** held-out `[771, 772, 773, 774, 775]` only; dev seeds `[60, 61, 62]` were the only seeds used for design and the official dev diagnostic (`results/fcll_stage2_dev.json`). Held-out seeds were never generated or run before the registration commit. The runner reserves `heldout_seeds_reserved_not_run = []` in held-out mode.
- **Environment:** Colab CPU runtime, Linux 6.6.159+ x86_64, 2 vCPUs, Python 3.13.18, PyTorch 2.14.1+cu130, psutil 5.9.5, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`; all tensors CPU and each child sets `torch.set_num_threads(1)`. A Tesla T4 GPU was attached to the runtime but **not used**. Energy `null` (not instrumented). Timing/RSS are descriptive only and were collected while two children shared the 2 vCPUs.
- **Launch note (no seed touched):** the first launch on the registration commit stopped at `git checkout` inside Colab because the untracked dev output `results/fcll_stage2_dev.json` would have been overwritten. The Python runner did not start and no held-out seed was generated; the untracked file was removed and the identical registered command was relaunched on the same commit (`2ffeb36`).
- **Reproducibility check within the run:** the `steps4` milestone at 450 steps reproduced the `base` final evaluation exactly for both models (e.g. `tiny_transformer` seen 0.775 / near 0.216 / extrap 0.166 / renamed 0.809), as expected from the identical first 30 epochs.
- **Cross-platform note (recorded at registration):** the dev diagnostic ran in this same Colab environment; `base` seed-60 `dense_mlp` matched the earlier local Windows Stage 1 `cover` seed 60 exactly, while `base` seed-60 `tiny_transformer` differed modestly from that local run (train 0.696 vs 0.729; near 0.281 vs 0.391), consistent with platform floating-point differences. Held-out was run in the same Colab environment as dev.
- **Tests:** `python tests/run_tests.py` passed 24/24 before registration (locally and in the Colab runtime) and before publish.

## Arms (all trained on depths 0-4; fixed 480-base budget expanded as shown)

| Arm | Training examples | Epochs | Optimizer steps | Examples seen | Role |
|---|---:|---:|---:|---:|---|
| `base` | 480 | 30 | 450 | 14,400 | Stage 1 `cover` reference |
| `data30_1ep` | 14,400 | 1 | 450 | 14,400 | diversity at fixed steps/budget |
| `steps4` | 480 | 120 | 1,800 | 57,600 | steps-only control |
| `data4` | 1,920 | 30 | 1,800 | 57,600 | intermediate joint arm |
| `data15` | 7,200 | 8 | 1,800 | 57,600 | primary joint arm |

Fixed models/optimizer: `tiny_transformer` (53,681 params, 214,724 bytes) primary and `dense_mlp` (16,385 params, 65,540 bytes) replication; Adam, lr 0.003, weight_decay 0.0, batch 32, cross-entropy `ignore_index=PAD`; no pretraining/curriculum/augmentation/meta-learning. Each eval split is 64 fresh examples: `seen` (depths 0-2), `near` (depths 3-4), `extrap` (depth 5), `renamed` (depths 0-2 renamed).

## Main held-out results (5 seeds; mean +/- population sd)

Exact sequence accuracy (greedy decode, strict full-sequence match). `Train exact` is on each arm's own training set (all arms depths 0-4):

| Arm | Model | Train exact | `seen` (0-2) | `near` (3-4) | `extrap` (5) | `renamed` (0-2 renamed) | Unique train contexts |
|---|---|---:|---:|---:|---:|---:|---:|
| `base` | `tiny_transformer` | 0.678 +/- 0.021 | 0.775 +/- 0.054 | 0.216 +/- 0.049 | 0.166 +/- 0.029 | 0.809 +/- 0.039 | 308 |
| `data30_1ep` | `tiny_transformer` | 0.616 +/- 0.008 | 0.844 +/- 0.026 | 0.247 +/- 0.039 | 0.169 +/- 0.040 | 0.875 +/- 0.046 | 5,300 |
| `steps4` | `tiny_transformer` | 0.987 +/- 0.021 | 0.853 +/- 0.066 | 0.244 +/- 0.025 | 0.147 +/- 0.040 | 0.850 +/- 0.029 | 308 |
| `data4` | `tiny_transformer` | 0.759 +/- 0.008 | 0.931 +/- 0.038 | 0.341 +/- 0.079 | 0.163 +/- 0.044 | 0.928 +/- 0.016 | 992 |
| `data15` | `tiny_transformer` | 0.731 +/- 0.013 | 0.963 +/- 0.021 | 0.366 +/- 0.051 | 0.212 +/- 0.061 | 0.969 +/- 0.017 | 2,992 |
| `base` | `dense_mlp` | 0.633 +/- 0.017 | 0.787 +/- 0.044 | 0.244 +/- 0.029 | 0.103 +/- 0.027 | 0.825 +/- 0.048 | 308 |
| `data30_1ep` | `dense_mlp` | 0.584 +/- 0.008 | 0.781 +/- 0.056 | 0.256 +/- 0.036 | 0.153 +/- 0.040 | 0.825 +/- 0.030 | 5,300 |
| `steps4` | `dense_mlp` | 0.731 +/- 0.004 | 0.784 +/- 0.063 | 0.253 +/- 0.063 | 0.134 +/- 0.052 | 0.816 +/- 0.025 | 308 |
| `data4` | `dense_mlp` | 0.636 +/- 0.007 | 0.825 +/- 0.057 | 0.259 +/- 0.045 | 0.197 +/- 0.045 | 0.825 +/- 0.029 | 992 |
| `data15` | `dense_mlp` | 0.621 +/- 0.007 | 0.834 +/- 0.048 | 0.297 +/- 0.068 | 0.203 +/- 0.061 | 0.850 +/- 0.016 | 2,992 |

Unique train contexts are the mean number of distinct source programs in each arm's generated training set (`base` 308 of 480 examples across 5 seeds; `data15` 2,992 of 7,200).

Token accuracy and cross-entropy loss (held-out splits; loss in nats):

| Arm | Model | `seen` token | `near` token | `extrap` token | `renamed` token | `seen` loss | `near` loss | `extrap` loss | `renamed` loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `tiny_transformer` | 0.842 | 0.480 | 0.397 | 0.869 | 0.303 | 1.421 | 1.880 | 0.293 |
| `data30_1ep` | `tiny_transformer` | 0.882 | 0.523 | 0.448 | 0.896 | 0.187 | 0.917 | 1.083 | 0.166 |
| `steps4` | `tiny_transformer` | 0.872 | 0.487 | 0.358 | 0.856 | 0.472 | 2.850 | 4.001 | 0.477 |
| `data4` | `tiny_transformer` | 0.963 | 0.618 | 0.438 | 0.951 | 0.069 | 0.906 | 1.509 | 0.080 |
| `data15` | `tiny_transformer` | 0.987 | 0.663 | 0.500 | 0.980 | 0.044 | 0.640 | 1.053 | 0.040 |
| `base` | `dense_mlp` | 0.784 | 0.509 | 0.410 | 0.815 | 0.288 | 1.028 | 1.322 | 0.248 |
| `data30_1ep` | `dense_mlp` | 0.792 | 0.504 | 0.429 | 0.836 | 0.273 | 0.938 | 1.161 | 0.224 |
| `steps4` | `dense_mlp` | 0.767 | 0.484 | 0.408 | 0.807 | 0.390 | 1.492 | 2.068 | 0.324 |
| `data4` | `dense_mlp` | 0.799 | 0.507 | 0.451 | 0.796 | 0.225 | 0.920 | 1.126 | 0.205 |
| `data15` | `dense_mlp` | 0.819 | 0.515 | 0.462 | 0.822 | 0.197 | 0.851 | 1.002 | 0.181 |

Token-level near accuracy is much higher than exact-sequence accuracy for every arm, but partial token correctness does not translate into exact sequences, and the ranking of arms on exact accuracy is preserved on loss (data-rich arms lower held-out loss; `steps4` raises held-out loss, especially for `tiny_transformer`).

**Paired per-seed effects vs `base` (exact accuracy; mean +/- sd, n=5):**

| Model | Arm | `seen` | `near` | `extrap` | `renamed` |
|---|---|---:|---:|---:|---:|
| `tiny_transformer` | `data30_1ep` | +0.069 +/- 0.038 | +0.031 +/- 0.046 | +0.003 +/- 0.046 | +0.066 +/- 0.044 |
| `tiny_transformer` | `steps4` | +0.078 +/- 0.031 | +0.028 +/- 0.035 | -0.019 +/- 0.036 | +0.041 +/- 0.023 |
| `tiny_transformer` | `data4` | +0.156 +/- 0.043 | +0.125 +/- 0.073 | -0.003 +/- 0.029 | +0.119 +/- 0.053 |
| `tiny_transformer` | `data15` | +0.188 +/- 0.046 | **+0.150 +/- 0.051** | +0.047 +/- 0.040 | +0.159 +/- 0.039 |
| `dense_mlp` | `data30_1ep` | -0.006 +/- 0.041 | +0.013 +/- 0.027 | +0.050 +/- 0.036 | +0.000 +/- 0.049 |
| `dense_mlp` | `steps4` | -0.003 +/- 0.030 | +0.009 +/- 0.041 | +0.031 +/- 0.043 | -0.009 +/- 0.046 |
| `dense_mlp` | `data4` | +0.037 +/- 0.039 | +0.016 +/- 0.020 | +0.094 +/- 0.052 | +0.000 +/- 0.037 |
| `dense_mlp` | `data15` | +0.047 +/- 0.026 | **+0.053 +/- 0.040** | +0.100 +/- 0.061 | +0.025 +/- 0.041 |

Seed-level paired near differences vs `base` (n=5): `tiny_transformer` `data15` [+0.172, +0.219, +0.062, +0.156, +0.141] (all five positive); `data4` [+0.109, +0.219, +0.000, +0.172, +0.125]; `steps4` [+0.062, +0.062, +0.016, -0.031, +0.031]; `data30_1ep` [+0.078, +0.078, -0.031, -0.016, +0.047]. `dense_mlp` `data15` [+0.078, +0.000, +0.016, +0.109, +0.062]; `steps4` [-0.031, -0.031, +0.000, +0.031, +0.078]; `data30_1ep` [+0.000, +0.062, -0.016, +0.000, +0.016]; `data4` [+0.016, +0.016, -0.016, +0.016, +0.047]. No inferential test is claimed; these are descriptive per-seed values.

### Pre-registered diagnostic labels

Thresholds (unchanged since registration and unchanged after dev or held-out): `near_gain_min = 0.20`, `near_mastery = 0.80`, `extrap_mastery = 0.50`; `supported` iff `near_gain >= 0.20` and `near_arm >= 0.80` and `extrap_arm >= 0.50`; `partial` iff `near_gain >= 0.20` only; otherwise `not_supported`. All criteria use seed means.

| Model | Arm | `near_base` | `near_arm` | `near_gain` (>=0.20?) | `extrap_base` | `extrap_arm` (>=0.50?) | `near_arm` >=0.80? | Label |
|---|---|---:|---:|---|---:|---:|---|---|
| `tiny_transformer` (primary) | `data30_1ep` | 0.2156 | 0.2469 | +0.0313 (fail) | 0.1656 | 0.1688 (fail) | no (fail) | **`data30_1ep_not_supported`** |
| `tiny_transformer` (primary) | `steps4` | 0.2156 | 0.2437 | +0.0281 (fail) | 0.1656 | 0.1469 (fail) | no (fail) | **`steps4_not_supported`** |
| `tiny_transformer` (primary) | `data4` | 0.2156 | 0.3406 | +0.1250 (fail) | 0.1656 | 0.1625 (fail) | no (fail) | **`data4_not_supported`** |
| `tiny_transformer` (primary) | `data15` | 0.2156 | 0.3656 | +0.1500 (fail) | 0.1656 | 0.2125 (fail) | no (fail) | **`data15_not_supported`** |
| `dense_mlp` (replication) | `data30_1ep` | 0.2438 | 0.2563 | +0.0125 (fail) | 0.1031 | 0.1531 (fail) | no (fail) | **`data30_1ep_not_supported`** |
| `dense_mlp` (replication) | `steps4` | 0.2438 | 0.2531 | +0.0094 (fail) | 0.1031 | 0.1344 (fail) | no (fail) | **`steps4_not_supported`** |
| `dense_mlp` (replication) | `data4` | 0.2438 | 0.2594 | +0.0156 (fail) | 0.1031 | 0.1969 (fail) | no (fail) | **`data4_not_supported`** |
| `dense_mlp` (replication) | `data15` | 0.2438 | 0.2969 | +0.0531 (fail) | 0.1031 | 0.2031 (fail) | no (fail) | **`data15_not_supported`** |

**Primary label (`data15`, `tiny_transformer`): `data15_not_supported`. Replication label (`data15`, `dense_mlp`): `data15_not_supported`.** No `supported` or `partial` label occurred anywhere in the matrix.

## Milestones and first reach

Only `steps4`, `data4`, `data15` have an intermediate milestone at 450 steps (end of the baseline budget); `base` and `data30_1ep` end at 450 steps. (`data4` has 60 steps/epoch, so its first milestone is at 480 steps, the nearest multiple of 60 after the 450-step budget.)

| Arm | Model | Step (epoch) | `seen` | `near` | `extrap` | `renamed` |
|---|---|---:|---:|---:|---:|---:|
| `steps4` | `tiny_transformer` | 450 (30) | 0.775 | 0.216 | 0.166 | 0.809 |
| `steps4` | `tiny_transformer` | 1,800 (120) | 0.853 | 0.244 | 0.147 | 0.850 |
| `data4` | `tiny_transformer` | 480 (8) | 0.766 | 0.228 | 0.166 | 0.791 |
| `data4` | `tiny_transformer` | 1,800 (30) | 0.931 | 0.341 | 0.163 | 0.928 |
| `data15` | `tiny_transformer` | 450 (2) | 0.784 | 0.237 | 0.153 | 0.828 |
| `data15` | `tiny_transformer` | 1,800 (8) | 0.963 | 0.366 | 0.212 | 0.969 |
| `steps4` | `dense_mlp` | 450 (30) | 0.787 | 0.244 | 0.103 | 0.825 |
| `steps4` | `dense_mlp` | 1,800 (120) | 0.784 | 0.253 | 0.134 | 0.816 |
| `data4` | `dense_mlp` | 480 (8) | 0.787 | 0.212 | 0.138 | 0.809 |
| `data4` | `dense_mlp` | 1,800 (30) | 0.825 | 0.259 | 0.197 | 0.825 |
| `data15` | `dense_mlp` | 450 (2) | 0.772 | 0.247 | 0.156 | 0.816 |
| `data15` | `dense_mlp` | 1,800 (8) | 0.834 | 0.297 | 0.203 | 0.850 |

At the baseline budget (450 steps) the data-rich arms had not yet gained much on `near` (Transformer: `data15` 0.237, `data4` 0.228 vs `base` 0.216); most of their near improvement arrived between the 450-step milestone and the final 1,800-step evaluation, in contrast to `steps4` where the extra 1,350 steps on 480 examples left `near` at 0.244 (Transformer) / 0.253 (MLP) and increased held-out loss. Training exact accuracy at final: `tiny_transformer` `steps4` 0.987 vs `base` 0.678; `data15` 0.731; `dense_mlp` `steps4` 0.731 vs `base` 0.633; `data15` 0.621. Final train loss/token accuracy: `tiny_transformer` `steps4` 0.018 / 0.994, `data15` 0.381 / 0.782, `base` 0.363 / 0.766; `dense_mlp` `steps4` 0.273 / 0.798, `data15` 0.565 / 0.626, `base` 0.564 / 0.659.

**First reach (exact accuracy, fraction of seeds and mean step where reached, evaluated at milestones only):**

| Arm | Model | `seen` >=0.50 | `seen` >=0.80 | `seen` >=0.95 | `renamed` >=0.50 | `renamed` >=0.80 | `renamed` >=0.95 |
|---|---|---|---|---|---|---|---|
| `base` | `tiny_transformer` | 5/5 (450) | 1/5 (450) | 0/5 | 5/5 (450) | 2/5 (450) | 0/5 |
| `data30_1ep` | `tiny_transformer` | 5/5 (450) | 4/5 (450) | 0/5 | 5/5 (450) | 4/5 (450) | 0/5 |
| `steps4` | `tiny_transformer` | 5/5 (450) | 4/5 (1462) | 0/5 | 5/5 (450) | 5/5 (1260) | 0/5 |
| `data4` | `tiny_transformer` | 5/5 (480) | 5/5 (1272) | 2/5 (1800) | 5/5 (480) | 5/5 (1008) | 1/5 (1800) |
| `data15` | `tiny_transformer` | 5/5 (450) | 5/5 (990) | 3/5 (1800) | 5/5 (450) | 5/5 (990) | 4/5 (1800) |
| `base` | `dense_mlp` | 5/5 (450) | 2/5 (450) | 0/5 | 5/5 (450) | 4/5 (450) | 0/5 |
| `data30_1ep` | `dense_mlp` | 5/5 (450) | 2/5 (450) | 0/5 | 5/5 (450) | 3/5 (450) | 0/5 |
| `steps4` | `dense_mlp` | 5/5 (450) | 2/5 (450) | 0/5 | 5/5 (450) | 5/5 (720) | 0/5 |
| `data4` | `dense_mlp` | 5/5 (480) | 3/5 (920) | 0/5 | 5/5 (480) | 3/5 (480) | 0/5 |
| `data15` | `dense_mlp` | 5/5 (450) | 4/5 (1462) | 0/5 | 5/5 (450) | 5/5 (990) | 0/5 |

Because each arm has only one or two checkpoints, "first reach" is coarse and descriptive; `seen`/`renamed` are evaluated only at 450 and 1,800 steps (480 for `data4`'s first milestone), so these counts are not comparable to Stage 1's per-epoch curves.

## Resources (descriptive only; energy `null`)

| Arm | Model | Params | Model bytes | Steps | Update writes | Train data bytes | Train wall s (mean +/- sd) | Train CPU s (mean +/- sd) | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `tiny_transformer` | 53,681 | 214,724 | 450 | 72,469,350 | 160,512 | 13.86 +/- 0.81 | 11.69 +/- 0.48 | 821 MB |
| `data30_1ep` | `tiny_transformer` | 53,681 | 214,724 | 450 | 72,469,350 | 5,322,240 | 14.24 +/- 0.57 | 12.05 +/- 0.36 | 831 MB |
| `steps4` | `tiny_transformer` | 53,681 | 214,724 | 1,800 | 289,877,400 | 160,512 | 51.59 +/- 1.81 | 43.22 +/- 1.51 | 822 MB |
| `data4` | `tiny_transformer` | 53,681 | 214,724 | 1,800 | 289,877,400 | 669,696 | 52.75 +/- 2.22 | 44.61 +/- 1.42 | 823 MB |
| `data15` | `tiny_transformer` | 53,681 | 214,724 | 1,800 | 289,877,400 | 2,580,480 | 54.61 +/- 1.52 | 46.25 +/- 1.29 | 826 MB |
| `base` | `dense_mlp` | 16,385 | 65,540 | 450 | 22,119,750 | 160,512 | 2.06 +/- 0.23 | 1.83 +/- 0.10 | 812 MB |
| `data30_1ep` | `dense_mlp` | 16,385 | 65,540 | 450 | 22,119,750 | 5,322,240 | 2.36 +/- 0.48 | 1.79 +/- 0.06 | 821 MB |
| `steps4` | `dense_mlp` | 16,385 | 65,540 | 1,800 | 88,479,000 | 160,512 | 8.60 +/- 0.12 | 6.55 +/- 0.09 | 812 MB |
| `data4` | `dense_mlp` | 16,385 | 65,540 | 1,800 | 88,479,000 | 669,696 | 8.30 +/- 0.33 | 6.46 +/- 0.12 | 813 MB |
| `data15` | `dense_mlp` | 16,385 | 65,540 | 1,800 | 88,479,000 | 2,580,480 | 6.87 +/- 1.38 | 6.11 +/- 0.78 | 816 MB |

Wall/CPU include milestone evaluation; children ran two at a time on 2 shared vCPUs (`--workers 2`), so timing is not a controlled comparison. Model parameters/bytes/update writes are identical within a model across arms; larger training-set arms store more training data bytes. Peak RSS is dominated by the PyTorch/process baseline (about 810-830 MB), so it cannot compare model memory. Energy was not instrumented (`energy_joules = null` in the summary and in all 50 records); no energy, 80% reduction, or efficiency claim is made.

## Dev diagnostic (seeds 60-62 only; not held-out)

Recorded before registration in [the protocol](STAGE2_PROTOCOL_FCLL.md): `results/fcll_stage2_dev.json`, 30 isolated children, 486.9 s, `--workers 2`, same Colab CPU runtime, energy `null`. All four non-base arms were `not_supported` for both models. `tiny_transformer` near: `base` 0.281, `data30_1ep` 0.333 (+0.052), `steps4` 0.312 (+0.031), `data4` 0.391 (+0.109), `data15` 0.453 (+0.172); `dense_mlp` near: `base` 0.323, `data30_1ep` 0.297 (-0.026), `steps4` 0.302 (-0.021), `data4` 0.344 (+0.021), `data15` 0.339 (+0.016). Dev `data15` Transformer near gain (+0.172) was larger than held-out (+0.150) but still below 0.20 in both. No threshold, seed, arm, or metric was changed between dev and held-out.

## Limits

- Five held-out seeds, two small fixed models, one task (`compositional_commands`), three diversity levels plus two single-factor controls; 64 examples per eval split; exact-match is strict; no tuning of learning rate, architecture, or schedule; no pretraining or augmentation.
- Timing/RSS are descriptive under a shared 2-vCPU runtime with `--workers 2`; energy is unmeasured (`null`); no hardware-efficiency or parameter-efficiency comparison is claimed (params are fixed within a model across arms by design).
- The diagnostic can only speak to whether these particular conventional baselines close the near/extrapolation gap under the registered data/steps scaling arms on synthetic commands. It does not test other architectures, optimizers, curricula, or tasks, and it does not support any fast-learning, few-shot, capability, or novelty claim.
- Negative/inconclusive result preserved: neither the primary arm nor any control passed the pre-registered thresholds; no threshold was revised and no held-out rerun was made. No H15 hypothesis and no Stage 2 mechanism modification is derived from this result. H14 remains `killed_stage1_resource_failed` (no Stage 2); H13/H08/H05/H07 remain killed.

**Raw artifacts:** `results/fcll_stage2_results.json` (held-out, 50 records), `results/fcll_stage2_dev.json` (dev, 30 records), `results/fcll_stage2_results.json` `environment` block, and the registered protocol `docs/STAGE2_PROTOCOL_FCLL.md`.
