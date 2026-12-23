# Cycle 6 Stage 1 — FCLL depth-coverage diagnostic: held-out results

**Protocol version:** `fcll-stage1-diagnostic-v1` (pre-registered in commit `a9b4fd17e6965de9ab54aa53483cf6138a9ce411`)
**Run date:** 2026-12-23
**Status:** `heldout_registered_protocol_completed` — **both models: `coverage_not_supported`**
**Links:** [Protocol](STAGE1_PROTOCOL_FCLL.md) · [Cycle 6 plan](CYCLE6_PLAN.md) · [Stage 0 dev sanity](STAGE0_RESULTS_FCLL.md) · [raw held-out](../results/fcll_stage1_results.json) · [raw dev](../results/fcll_stage1_dev.json)

---

## Verdict

**Primary (`tiny_transformer`): `coverage_not_supported`. Replication (`dense_mlp`): `coverage_not_supported`.** On fresh held-out seeds **761–765**, adding training depths 3–4 at the fixed 480-example / 30-epoch budget (`cover`) raised near-depth (3–4) exact accuracy by **+0.134** for `tiny_transformer` and **+0.150** for `dense_mlp` over depths 0–2 only (`std`), short of the pre-registered `near_gain_min = 0.20`. `cover` near accuracy reached only **0.263 / 0.266** (threshold `near_mastery = 0.80`) and depth-5 `extrap` accuracy only **0.131 / 0.125** (threshold `extrap_mastery = 0.50`). All three pre-registered criteria therefore failed for both models.

Data coverage at this budget is **not sufficient** to close the depth-generalization gap of the fixed conventional baselines; it gives a modest improvement on near/extrap while reducing seen, renamed, and training exact accuracy at fixed epochs. No threshold was changed and no rerun was made after inspection. This is a narrow negative/inconclusive diagnostic on synthetic commands; it is **not** evidence of fast/few-shot learning, parameter efficiency, broader capability, or novelty. No H15 hypothesis exists and no Stage 2 modification is selected from this result.

## Execution and integrity

- **One held-out run** completed all **20** isolated children (2 arms × 2 models × 5 seeds) in 329.3 s; output `results/fcll_stage1_results.json` (`mode=heldout`, `protocol_commit=a9b4fd17e6965de9ab54aa53483cf6138a9ce411`); no crash, no amendments, no protocol/code changes between registration commit and run.
- **Seeds:** held-out `[761, 762, 763, 764, 765]` only; dev seeds `[60, 61, 62]` were the only seeds used for design and the official dev diagnostic (`results/fcll_stage1_dev.json`, also `coverage_not_supported` for both models). Held-out seeds were never generated or run before the registration commit.
- **Environment:** Windows 11 laptop CPU (Intel64 Family 6 Model 142, 8 logical CPUs; PyTorch single-threaded per protocol), Python 3.12.10, psutil 7.2.2; energy `null` (not instrumented).
- **Kaggle note:** a browser session on Kaggle was verified with `nvidia-smi` (2× Tesla T4, 15 GiB each) but after a session restart the Kaggle web session returned `Permission 'users.get' was denied` and showed as logged out. No experiment ran on Kaggle; the official run used the local CPU runner unchanged. This is recorded for transparency, not as a protocol deviation.
- **Tests:** smoke suite 23/23 passed before registration. Energy is `null`; no energy or 80% claim is made.

## Main held-out results (5 seeds; mean ± population sd)

Exact sequence accuracy (greedy decode, strict full-sequence match). `Train exact` is on each arm's own training distribution (`std` depths 0–2; `cover` depths 0–4):

| Arm | Model | Train exact | `seen` (0–2) | `near` (3–4) | `extrap` (5) | `renamed` (0–2) |
|---|---|---:|---:|---:|---:|---:|
| `std` (0–2) | `tiny_transformer` | 0.982 ± 0.010 | 0.916 ± 0.029 | 0.128 ± 0.032 | 0.056 ± 0.038 | 0.888 ± 0.012 |
| `std` (0–2) | `dense_mlp` | 0.890 ± 0.015 | 0.897 ± 0.036 | 0.116 ± 0.050 | 0.031 ± 0.017 | 0.838 ± 0.023 |
| `cover` (0–4) | `tiny_transformer` | 0.712 ± 0.046 | 0.859 ± 0.058 | 0.263 ± 0.038 | 0.131 ± 0.034 | 0.816 ± 0.033 |
| `cover` (0–4) | `dense_mlp` | 0.629 ± 0.028 | 0.853 ± 0.050 | 0.266 ± 0.057 | 0.125 ± 0.028 | 0.797 ± 0.022 |

Token accuracy (for the near/extrap failure, partial correctness remains higher than exact):

| Arm | Model | `seen` token | `near` token | `extrap` token | `renamed` token |
|---|---|---:|---:|---:|---:|
| `std` | `tiny_transformer` | 0.917 ± 0.017 | 0.279 ± 0.037 | 0.176 ± 0.018 | 0.901 ± 0.024 |
| `std` | `dense_mlp` | 0.890 ± 0.030 | 0.280 ± 0.010 | 0.166 ± 0.009 | 0.818 ± 0.036 |
| `cover` | `tiny_transformer` | 0.861 ± 0.048 | 0.517 ± 0.022 | 0.404 ± 0.034 | 0.818 ± 0.016 |
| `cover` | `dense_mlp` | 0.822 ± 0.076 | 0.533 ± 0.033 | 0.430 ± 0.023 | 0.766 ± 0.011 |

**Paired per-seed effects (`cover − std`, exact accuracy; mean ± sd, n=5):**

| Model | `seen` | `near` | `extrap` | `renamed` |
|---|---:|---:|---:|---:|
| `tiny_transformer` | −0.056 ± 0.065 | **+0.134 ± 0.036** | +0.075 ± 0.044 | −0.072 ± 0.029 |
| `dense_mlp` | −0.044 ± 0.047 | **+0.150 ± 0.032** | +0.094 ± 0.036 | −0.041 ± 0.035 |

### Pre-registered diagnostic labels

| Model | `near_std` | `near_cover` | `near_gain` (≥0.20 required) | `extrap_std` | `extrap_cover` (≥0.50 required) | `near_cover` ≥0.80? | Label |
|---|---:|---:|---:|---:|---:|---|---|
| `tiny_transformer` (primary) | 0.1281 | 0.2625 | +0.1344 (**fail**) | 0.0563 | 0.1313 (**fail**) | no (**fail**) | **`coverage_not_supported`** |
| `dense_mlp` (replication) | 0.1156 | 0.2656 | +0.1500 (**fail**) | 0.0313 | 0.1250 (**fail**) | no (**fail**) | **`coverage_not_supported`** |

No label threshold was modified after seeing dev or held-out. Dev diagnostic (seeds 60–62) had the same label for both models (near gains +0.146 / +0.161).

## Learning curves and first reach

`seen` exact accuracy was evaluated every epoch 1–30; `seen_auc` = mean over epochs 1–30.

| Arm | Model | `seen_auc` | First ≥0.50 | First ≥0.80 | First ≥0.95 |
|---|---|---:|---|---|---|
| `std` | `tiny_transformer` | 0.831 ± 0.017 | 5/5 (mean epoch 1.8, step 27) | 5/5 (epoch 5.8, step 87) | 1/5 (epoch 20.0, step 300) |
| `std` | `dense_mlp` | 0.809 ± 0.027 | 5/5 (epoch 1.2, step 18) | 5/5 (epoch 8.8, step 132) | 1/5 (epoch 23.0, step 345) |
| `cover` | `tiny_transformer` | 0.736 ± 0.022 | 5/5 (epoch 2.8, step 42) | 5/5 (epoch 13.6, step 204) | 0/5 |
| `cover` | `dense_mlp` | 0.764 ± 0.028 | 5/5 (epoch 3.0, step 45) | 5/5 (epoch 9.8, step 147) | 0/5 |

`cover` learned `seen` more slowly and lower than `std` at the same 480-example/30-epoch budget, while slightly improving the non-seen splits.

## Exploratory diagnostics

**Linear ridge probe (first target token, pooled encoder representation):** mean accuracy over all seeds (label coverage 1.00 in every split).

| Arm | Model | `seen` | `near` | `extrap` | `renamed` |
|---|---|---:|---:|---:|---:|
| `std` | `tiny_transformer` | 0.941 | 0.572 | 0.516 | 0.938 |
| `std` | `dense_mlp` | 0.922 | 0.572 | 0.488 | 0.884 |
| `cover` | `tiny_transformer` | 0.925 | 0.631 | 0.547 | 0.881 |
| `cover` | `dense_mlp` | 0.925 | 0.628 | 0.566 | 0.869 |

The first output token is partly linearly readable from pooled encoder states even on near/extrap splits, while exact full-sequence accuracy stays low; this probe is exploratory and does **not** establish causal use of any representation.

**Unit-deletion ablation (96 units, first 32 `seen` examples; drop in greedy exact accuracy; all seeds informative baseline ≥0.50):**

| Arm | Model | Layer | Baseline exact | Mean drop | Max drop | Units with drop >0 (mean/96) | Units with drop ≥0.05 (mean/96) |
|---|---|---|---:|---:|---:|---:|---:|
| `std` | `tiny_transformer` | encoder FF `linear1` | 0.900 ± 0.031 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 |
| `cover` | `tiny_transformer` | encoder FF `linear1` | 0.850 ± 0.054 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 0.0 |
| `std` | `dense_mlp` | first hidden layer | 0.888 ± 0.042 | 0.0029 ± 0.0057 | 0.0375 ± 0.0125 | 15.0 | 0.6 |
| `cover` | `dense_mlp` | first hidden layer | 0.844 ± 0.063 | ≈0.000 ± 0.0065 | 0.0500 ± 0.0375 | 8.4 | 3.2 |

Ablation is a coarse sensitivity check on 32 examples, not a circuit/mechanism claim. Transformer encoder FF single-unit deletion had zero effect on seen exact accuracy at this budget, suggesting distributed/decoder-mediated or inactive units; MLP individual-unit effects were small.

## Resource accounting (same run)

| Arm | Model | Params | Model bytes | Steps | Examples seen | Logical update writes | Train data bytes | Train wall (s) | Train CPU (s) | Peak RSS (MB, in-process) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `std` | `tiny_transformer` | 53,681 | 214,724 | 450 | 14,400 | 72,469,350 | 65,280 | 10.32 ± 0.59 | 9.32 ± 0.68 | 468.8 ± 1.5 |
| `std` | `dense_mlp` | 16,385 | 65,540 | 450 | 14,400 | 22,119,750 | 65,280 | 3.83 ± 0.30 | 2.85 ± 0.12 | 462.3 ± 0.7 |
| `cover` | `tiny_transformer` | 53,681 | 214,724 | 450 | 14,400 | 72,469,350 | 153,600 | 18.11 ± 2.61 | 16.46 ± 2.24 | 480.1 ± 1.7 |
| `cover` | `dense_mlp` | 16,385 | 65,540 | 450 | 14,400 | 22,119,750 | 153,600 | 5.21 ± 1.26 | 3.99 ± 1.02 | 468.2 ± 1.0 |

- **Arm comparison:** `cover` has identical params/model bytes/steps/examples seen/logical update writes, but 2.35× training-data bytes (153,600 vs 65,280) and slower training wall (1.75× for Transformer, 1.36× for MLP), reflecting longer sequences from depths 3–4 and fixed epochs. This is not a matched-example-per-depth comparison (effective epochs per depth ~6 vs ~10 for `std`).
- **RSS:** in-process process peak sampled RSS (~462–480 MB) is dominated by the Python/PyTorch baseline and cannot isolate model-specific memory; don't compare architectures on it.
- **Inference timing (mean of per-seed median over 3 timed trials, 64 examples/split, wall µs/sample):**

| Arm | Model | `seen` | `near` | `extrap` | `renamed` |
|---|---|---:|---:|---:|---:|
| `std` | `tiny_transformer` | 509 | 791 | 603 | 480 |
| `std` | `dense_mlp` | 141 | 127 | 109 | 128 |
| `cover` | `tiny_transformer` | 566 | 1523 | 1482 | 548 |
| `cover` | `dense_mlp` | 190 | 365 | 356 | 174 |

Timing is environment-specific and noisy on this laptop; only within-run comparisons are meaningful. Energy `null`; no resource/efficiency gate is attached to Stage 1.

## Interpretation and limits

- **What the result says:** at fixed 480-example/30-epoch budget with these two fixed architectures and optimizer, adding depths 3–4 yields a modest near-depth improvement (+0.13–0.15 exact) and small depth-5 improvement, but nowhere near mastery and below the pre-registered substantial-gain threshold. The Stage 0 depth gap is therefore not mainly a simple missing-depth-coverage problem at this budget; coverage dilution (same epochs spread over five depths instead of three) may trade off against the benefit.
- **What it does not say:** it does not show that coverage can never help with more data/epochs, other architectures, optimizers, curricula, or explicit systematicity mechanisms; none of those were varied. It does not establish a fast-learning, parameter-efficiency, general-capability, frontier, or novelty claim. The probe/ablation results are exploratory only.
- **Decision:** keep both labels `coverage_not_supported`; no Stage 2 modification is selected from this run; no H15 hypothesis exists. A future step would require a new narrow, separately pre-registered diagnostic (e.g., architecture/optimization/representation or systematicity intervention) on fresh seeds, not a threshold change or post-hoc rerun.

## Reproduce

```powershell
# after checking out registration commit (or any later commit with unchanged runner/protocol)
python experiments/run_fcll_stage1.py heldout a9b4fd17e6965de9ab54aa53483cf6138a9ce411
```

Outputs: `results/fcll_stage1_results.json`, `results/fcll_stage1_heldout.log`. Dev diagnostic: `python experiments/run_fcll_stage1.py dev` (seeds 60–62 only). Smoke tests: `python tests/run_tests.py` (23/23).
