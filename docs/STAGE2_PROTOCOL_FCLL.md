# Cycle 6 Stage 2 — FCLL data-vs-steps scaling diagnostic (pre-registered protocol)

**Protocol version:** `fcll-stage2-scaling-v1`
**Registered:** 2026-12-23 — this document, runner, and code are committed **before** any held-out seed 771–775 is generated or run.
**Status:** pre-registered; held-out pending at registration. **Completed 2026-12-24:** held-out seeds 771–775 run once (50 isolated children, 836.8 s, energy `null`); all arms `not_supported` for both models — see [`STAGE2_RESULTS_FCLL.md`](STAGE2_RESULTS_FCLL.md).
**Links:** [Cycle 6 plan](CYCLE6_PLAN.md) · [Stage 1 results](STAGE1_RESULTS_FCLL.md) · [runner](../experiments/run_fcll_stage2.py) · [raw dev](../results/fcll_stage2_dev.json)

---

## 1. Single diagnostic question

Stage 1 (fresh held-out 761–765) found that adding training depths 3–4 at a fixed 480-example / 30-epoch budget did not reach near-depth (3–4) mastery or depth-5 extrapolation: `tiny_transformer` near 0.263 / extrap 0.131, `dense_mlp` near 0.266 / extrap 0.125; both `coverage_not_supported`.

**Question (only question):** *For the same compositional-commands task and fixed conventional models, is the Stage 1 near/extrapolation failure explained by too few unique training examples or by too few optimizer steps?*

We compare the Stage 1 `cover` baseline (480 examples, 30 epochs, 450 steps) against arms that (a) increase unique data at a fixed step budget, (b) increase optimizer steps with the same 480 examples, and (c) increase data at a matched 4× step budget (1,800 steps). This is a narrow scaling diagnostic, not a new mechanism and not a capability, fast-learning, parameter-efficiency, energy, frontier, or novelty claim. No H15 hypothesis exists.

## 2. Pre-registration rules

- Dev seeds **60, 61, 62** are the only seeds used for development and for the official dev diagnostic (reported separately).
- Held-out seeds **771, 772, 773, 774, 775** were never generated or run before this commit; no explicit seed use appears in repository or vault docs/code.
- No tuning, threshold revision, seed replacement, or repeat held-out run after inspecting held-out results. One held-out run, command in §8.
- A crash before `results/fcll_stage2_results.json` is written is preserved and disclosed; only clear implementation bugs (not tasks, arms, seeds, metrics, thresholds, or analysis) may be fixed in a formal amendment before any rerun.
- All arms and both models run for every held-out seed; nothing is dropped after inspection.
- `tiny_transformer` is the pre-specified primary model; `dense_mlp` is the replication check.

## 3. Task, data, and fixed arms

**Task:** `compositional_commands` from `freefall_origin.fcll` (unchanged from Stage 1: deterministic mini-language, exact oracle, 6 leaf words, `repeat`/`reverse`/`then`, vocab 17 incl. specials, `max_in=32`, `max_out=16`, up to 200 retries before leaf fallback). Train and eval generators are identical to Stage 1; eval splits are 64 fresh examples each per seed: `seen` (depth 0–2), `near` (depths 3–4, no rename), `extrap` (depth 5), `renamed` (depth 0–2, cyclic derangement).

All arms train on depths `(0, 1, 2, 3, 4)` (the Stage 1 `cover` distribution); only training-set size and epoch count vary. Batch size 32 throughout.

| Arm | Train examples | Epochs | Optimizer steps | Examples seen | Role |
|---|---:|---:|---:|---:|---|
| `base` | 480 | 30 | 450 | 14,400 | identical to Stage 1 `cover` |
| `data30_1ep` | 14,400 | 1 | 450 | 14,400 | ~30× data at same steps/examples seen |
| `steps4` | 480 | 120 | 1,800 | 57,600 | 4× steps on same 480 examples |
| `data4` | 1,920 | 30 | 1,800 | 57,600 | 4× data at matched 1,800 steps |
| `data15` | 7,200 | 8 | 1,800 | 57,600 | 15× data at matched 1,800 steps; primary arm |

At fixed 1,800 optimizer steps the three arms `steps4` / `data4` / `data15` vary unique data (480 / 1,920 / 7,200) while keeping optimizer steps and examples seen equal. `data30_1ep` tests data diversity at the baseline 450-step budget. Unique training sequences and depth counts are recorded per arm and seed from the generated data.

**Models and training (fixed, same as Stage 1):** `tiny_transformer` (d_model 48, 1 encoder + 1 decoder layer, 4 heads, FF 96, max_len 96, 53,681 params) and `dense_mlp` (d_model 48, pooled encoder, MLP decoder hidden 96, max_len 96, 16,385 params). Adam, lr 0.003, weight_decay 0.0, batch size 32, cross-entropy with `ignore_index=PAD`, one PyTorch CPU thread, no pretraining/meta-learning/curriculum/data augmentation. Model init from `BASE_MODEL + seed`, epoch shuffle from `BASE_MODEL + 700 + seed` (same as Stage 1); epochs per arm as in the table.

## 4. Metrics

1. **Final exact accuracy** (greedy decode, strict full-sequence match), token accuracy, and loss on `seen`, `near`, `extrap`, `renamed`; final train exact/token/loss on each arm's own training set (full set).
2. **Milestone evaluations:** all four eval splits at milestone optimizer steps **450** and **1,800**, recorded at the end of the epoch where the step count first reaches/exceeds the milestone (actual step and epoch stored, since epochs contain different numbers of batches). First-reach for each split at thresholds 0.50 / 0.80 / 0.95 is computed over these milestone evaluations only (coarse; not every step).
3. **Paired effects:** per-seed difference `arm − base` in final exact/token accuracy and loss on each split (mean ± population sd, n = seeds).
4. **Data accounting:** training examples, unique source sequences, unique sequences by depth, input bytes, depth counts, source/target length summaries.
5. **Compute/parameter accounting:** params, model_bytes = 4 × params, optimizer steps, examples_seen = steps × batch_size, logical_update_writes = steps × params × 3, training data bytes.
6. **Training cost:** ResourceMonitor wall/CPU seconds and sampled peak RSS around training (including milestone eval time; inner loop-only wall/CPU also recorded). Timing/RSS are descriptive only on the execution host; children are independent processes with one PyTorch CPU thread each and may share the runtime's 2 vCPUs under `--workers 2`, so wall time is not a controlled comparison. Energy is **`null`** (not instrumented). No energy, efficiency, or resource-gate claim is made.
7. **Not part of Stage 2:** representation probes, unit-deletion ablations, and inference timing are omitted from this scaling diagnostic.

## 5. Pre-specified diagnostic labels

For each model, seed means over the official held-out seeds (paired per-seed diffs vs `base`). For every non-base arm `X`:

- `near_arm`, `extrap_arm` = mean final exact accuracy of arm `X` on `near` / `extrap`.
- `near_gain` = mean paired `X − base` exact accuracy on `near`.
- Thresholds (unchanged from Stage 1): `near_gain_min = 0.20`, `near_mastery = 0.80`, `extrap_mastery = 0.50`.
- Label: **`<X>_supported`** iff `near_gain ≥ 0.20` and `near_arm ≥ 0.80` and `extrap_arm ≥ 0.50`; **`<X>_partial`** iff the first rule fails but `near_gain ≥ 0.20`; **`<X>_not_supported`** otherwise.

Primary diagnostic: `data15` vs `base` (primary model `tiny_transformer`, replication `dense_mlp`). Pre-specified controls: `steps4` (step-only), `data30_1ep` (fixed-step diversity), `data4` (intermediate dose). Labels are diagnostic only: even `supported` would only mean these fixed conventional baselines' near/extrap accuracy improved at a larger data/step budget on this toy task; it is not a capability, fast-learning, parameter-efficiency, novelty, or frontier claim. Negative/partial results are published with equal prominence; no post-hoc arm or threshold is invented.

## 6. Predictions and interpretation rules

- If `data15`/`data4` or `data30_1ep` improves near/extrap while `steps4` does not: missing **unique data / data diversity** (not optimizer steps) is a major bottleneck at this budget.
- If `steps4` improves similarly to the matched-step data arms: repeating the same 480 examples for more steps is sufficient; data quantity is not the limiter.
- If none reaches `partial`/`supported`: neither 4× steps nor up to 30× data at these budgets closes the gap; representation/inductive-bias or objective changes would be the next candidates (not tested here).
- No thresholds are added, removed, or reweighted after seeing dev or held-out results.

## 7. Development provenance and disclosures

- Stage 0 dev sanity and Stage 1 design/dev/held-out results are in `docs/STAGE0_RESULTS_FCLL.md`, `docs/STAGE1_PROTOCOL_FCLL.md`, `docs/STAGE1_RESULTS_FCLL.md`, `results/fcll_stage1_dev.json`, `results/fcll_stage1_results.json` (held-out 761–765, used once, not reused here).
- Exploratory dev-only probes (seed 60 only, not confirmatory) motivated this design: longer training on 480 `cover` examples (240–480 epochs, 3,600–7,200 steps) reached train exact 1.0 / 0.95 but near stayed 0.33–0.31 and extrap 0.14–0.13; 2-layer/64-dim variants at 480 examples did not improve near/extrap; 16× random data (7,680×30, 7,200 steps) reached near 0.547/0.344 and extrap 0.266/0.234 (Transformer/MLP); 1,920×30 gave 0.344/0.375 near; 480 unique deep-skewed examples gave near 0.328/0.297; copy-attention and tied embeddings at 480 did not help; a 7,200×8 (1,800-step) probe gave Transformer near 0.453 / extrap 0.281. These single-seed dev probes are exploratory and not used as confirmatory evidence; held-out seeds 771–775 were untouched.
- **Official dev diagnostic (dev seeds 60–62 only; not held-out; Colab CPU runtime, 2026-12-23 UTC):** `results/fcll_stage2_dev.json` — 30 isolated children (5 arms × 2 models × 3 seeds) completed in 486.9 s wall with `--workers 2` (Linux x86_64, 2 vCPUs, Python 3.13.18, PyTorch 2.14.1+cu130, psutil 5.9.5; T4 GPU present but unused; energy `null`). Thresholds were **not** changed after seeing dev. All four non-base arms label `not_supported` for both models. `tiny_transformer`: `base` near 0.281 / extrap 0.188; `data30_1ep` near 0.333 (+0.052) / extrap 0.172; `steps4` near 0.312 (+0.031) / extrap 0.141; `data4` near 0.391 (+0.109) / extrap 0.188; `data15` near 0.453 (+0.172) / extrap 0.234 (+0.047) — largest dev near gain, still short of near gain 0.20, near 0.80, and extrap 0.50. `dense_mlp`: `base` near 0.323 / extrap 0.130; `data30_1ep` 0.297 (−0.026) / 0.167; `steps4` 0.302 (−0.021) / 0.109; `data4` 0.344 (+0.021) / 0.214; `data15` 0.339 (+0.016) / 0.156 (+0.026). `steps4` raised Transformer train exact to 0.983 (train loss 0.018) without improving near/extrap (eval loss worse). Cross-platform note: `base` seed-60 `dense_mlp` exactly matched Stage 1 `cover` seed 60, while `tiny_transformer` seed 60 differed modestly from the local Windows run (train 0.696 vs 0.729; near 0.281 vs 0.391), consistent with cross-platform floating-point differences in CPU kernels; no code, seed, or threshold change was made, and held-out runs in this same Colab environment.
- Smoke tests pass 24/24 before registration (both locally and in the Colab runtime). Energy is `null` throughout.

## 8. Held-out execution and output

After committing this document, runner, and code, run exactly once on the Colab CPU runtime (fresh Linux runtime with 2 vCPUs; a T4 GPU is attached to the runtime but **not used** — all tensors are CPU and each child sets `torch.set_num_threads(1)`):

```bash
cd /content/repo && git checkout <protocol_commit_sha> && python experiments/run_fcll_stage2.py heldout <protocol_commit_sha> --workers 2
```

- Output: `results/fcll_stage2_results.json` and `results/fcll_stage2_heldout.log`.
- Spawns one fresh child per `(arm, model, seed)` — 5 × 2 × 5 = 50 isolated children — and writes the summary only after all children complete. `--workers 2` keeps two children running on the runtime's 2 vCPUs; timing/RSS are under shared-CPU conditions and descriptive only.
- `protocol_commit` records the registration commit SHA; the run uses the repository checked out at that commit with no post-registration code changes. The output `environment` block records the actual host, Python, PyTorch, and CPU details.

## 9. Amendments

None at registration. Any post-registration bug fix or environment deviation must be recorded here with timestamp and reason before any rerun.
