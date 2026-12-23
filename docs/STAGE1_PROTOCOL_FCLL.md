# Cycle 6 Stage 1 — FCLL depth-coverage diagnostic (pre-registered protocol)

**Protocol version:** `fcll-stage1-diagnostic-v1`
**Registered:** 2026-12-23 — this document, the diagnostics code, and `experiments/run_fcll_stage1.py` are committed **before** any held-out seed (761–765) is generated or run.
**Status:** pre-registered; held-out pending.
**Links:** [Cycle 6 plan](CYCLE6_PLAN.md) · [Stage 0 FCLL dev sanity](STAGE0_RESULTS_FCLL.md) · [runner](../experiments/run_fcll_stage1.py) · [raw dev diagnostic](../results/fcll_stage1_dev.json) · [raw held-out result](../results/fcll_stage1_results.json)

---

## 1. Single diagnostic question

Stage 0 dev sanity (seeds 60–62 only; not capability evidence) showed the same profile for both conventional baselines on compositional commands: high seen-depth accuracy (0.84–0.89) and renamed-word accuracy (0.81–0.89), but exact accuracy of about 0.156 on unseen depths 3–4. Leaf renaming was not the failure; depth generalization was.

**Question (only question):** *At a fixed 480-example training budget, fixed architectures, and fixed optimizer, does adding depths 3–4 to the training data ("cover") improve generalization to fresh examples at depths 3–4 ("near") and extrapolation to depth 5 ("extrap"), relative to the Stage 0 training set restricted to depths 0–2 ("std")?*

This is a data-coverage vs. inductive-bias diagnostic for the FCLL testbed. It is not a hypothesis about a new learning mechanism, not a capability claim, and not a fast/few-shot-learning or parameter-efficiency claim. No H15 hypothesis exists.

## 2. Pre-registration rules

- Dev seeds **60, 61, 62** are the only seeds used for development and for the official dev diagnostic (optional, reported separately).
- Held-out seeds **761, 762, 763, 764, 765** are fresh and were never generated or run before this commit.
- **No tuning, threshold revision, seed replacement, or repeat held-out run** after inspecting held-out results. One held-out run, command in §9.
- If a run crashes before `results/fcll_stage1_results.json` is written, preserve the crash log and disclose it. Only clear implementation bugs (not tasks, seeds, metrics, thresholds, or analysis) may be fixed, in a formal amendment recorded before the rerun.
- All arms and both models are run for every held-out seed; no model or seed is dropped after inspection.
- `tiny_transformer` is the pre-specified primary model; `dense_mlp` is the replication check. Both are determined before held-out.

## 3. Task and data

**Task:** `compositional_commands` from `freefall_origin.fcll` (deterministic mini-language, exact oracle).

- Vocabulary: 6 leaf words (`hi`, `hello`, `yo`, `bye`, `ok`, `go`), 3 prefix operators (`repeat`, `reverse`, `then`), 2 repeat counts (`2`, `3`).
- Expression grammar: leaf word at depth 0; at depth > 0, `reverse(expr)`, `repeat(n, expr)`, or `then(expr1, expr2)` with recursive depth decremented by 1. A `then` node has both children at depth − 1.
- Input = prefix token sequence; target = flat output word sequence (e.g., `repeat 2 then hi ok` → `hi ok hi ok`).
- Generator: `make_command_data(seed, split, n_examples, depths, renamed)`; per-example depth chosen uniformly from `depths`; deterministic per `(seed, split offset)`.
- Sampling bounds: `max_in=32`, `max_out=16`, up to 200 retries before fallback to the first leaf word (this bound is part of the Stage 0 generator and is unchanged; generated data summaries are stored per run).
- `renamed=True` applies a fixed cyclic derangement of the six leaf names to all leaves (operators and digits unchanged).

**Fixed arms (2):**

| Arm | Training depths | Training examples | Epochs | Effective epochs per depth (approx.) |
|---|---|---|---:|---|
| `std` | `(0, 1, 2)` | 480 | 30 | 10 |
| `cover` | `(0, 1, 2, 3, 4)` | 480 | 30 | 6 |

Both arms use the same number of examples, epochs, batch size, optimizer, and model configs; only the training-depth distribution changes.

**Fixed evaluation splits (4), 64 fresh examples each per seed:**

| Name | Generator split | Depths | Renamed | Role |
|---|---|---|---|---|
| `seen` | `seen_depth` | 0–2 | no | in-distribution reference; learning curve |
| `near` | `unseen_depth` | 3–4 | no | in-distribution for `cover`, OOD for `std`; primary diagnostic |
| `extrap` | `extrap_depth` | 5 | no | OOD for both arms; extrapolation diagnostic |
| `renamed` | `renamed_words` | 0–2 | yes | leaf-word renaming control |

All splits are generated deterministically from the seed; evaluation data are fresh samples (different RNG offsets from training).

## 4. Models and training (fixed)

Both models are conventional dense sequence-to-sequence networks trained by backprop + Adam, CPU-only, one PyTorch thread, on CUDA-unused laptop CPU or the equivalent single-thread CPU configuration of the runner. **No GPU training, no pretraining, no meta-learning, no curriculum, no data augmentation.**

| Model | Config | Parameters (17-symbol vocab incl. 6 special tokens) |
|---|---|---:|
| `tiny_transformer` | `d_model=48`, 1 encoder + 1 decoder layer, 4 heads, FF `96`, dropout 0, `max_len=96` | 53,681 |
| `dense_mlp` | `d_model=48`, pooled-encoder + per-token MLP decoder (`cat[enc_mean, tgt_emb+pos]` → Linear `96` → ReLU → Linear `17`), `max_len=96` | 16,385 |

**Training config (both arms, both models):** Adam, `lr=0.003`, `weight_decay=0.0`, batch size 32, 30 epochs, cross-entropy with `ignore_index=PAD`, deterministic shuffle from `BASE_MODEL + 700 + seed`, model init from `BASE_MODEL + seed`, `torch.set_num_threads(1)`. (For 480 examples, that is 15 batches/epoch × 30 = 450 optimizer steps per child.)

## 5. Metrics (all logged per seed and arm; summaries mean ± population sd across seeds)

1. **Final exact accuracy** (greedy decoding, target must equal predicted token sequence ignoring EOS/PAD) and **token accuracy** and **loss** on each of `seen`, `near`, `extrap`, `renamed`.
2. **Seen learning curve:** exact accuracy on `seen` after each epoch 1–30 (plus epoch 0); `seen_auc` = mean over epochs 1–30.
3. **First reach:** first epoch/step at which `seen` exact accuracy ≥ 0.50, ≥ 0.80, ≥ 0.95 (null if never).
4. **Paired effect:** per-seed difference `cover − std` in final exact accuracy on each split; mean, sd, n.
5. **Model/optimization cost:** parameter count, `model_bytes = 4 × params`, optimizer steps, training examples, `examples_seen = steps × batch_size`, `logical_update_writes = steps × params × 3`, input data bytes.
6. **Training cost:** child-process wall and CPU seconds measured by `ResourceMonitor` around training, plus in-loop training wall/CPU; peak sampled RSS and RSS delta (5 ms sampling). RSS includes the Python/PyTorch process baseline (~460–481 MB in Stage 0) and cannot isolate model memory; it is reported, not used for a claim.
7. **Inference timing:** after a non-timed warm-up, 3 timed `evaluate_model` calls per eval split; median wall and CPU seconds per sample. Recorded on the run environment; only within-run relative values are interpretable.
8. **Representation probe (exploratory):** pooled encoder representation (mean over non-pad input tokens of encoder hidden states — Transformer encoder memory or MLP pooled embedding) used as input to a closed-form standardized linear ridge classifier (`ridge=1.0`, unpenalized bias, one-vs-rest one-hot least squares) fit on the `std`/`cover` training examples' first target token and evaluated on each eval split. Report accuracy only over eval examples whose label appears in the training labels, with coverage. This probes whether the first output token is linearly readable from the pooled encoder representation; it does **not** establish causal use of a representation.
9. **Unit-deletion ablation (exploratory):** zero each of the 96 units of one layer in turn — MLP first hidden layer `net[0]` for `dense_mlp`; encoder first feed-forward `linear1` output for `tiny_transformer` — and measure the drop in greedy exact accuracy on the first 32 examples of `seen`. Report mean/max drop and counts of units with drop > 0 or ≥ 0.05. Drops are marked non-informative if baseline exact accuracy < 0.50. This is a coarse sensitivity check, not a circuit or mechanism claim.
10. **Energy:** `energy_joules = null`. Energy is not instrumented; no energy or 80% resource claim is made.

## 6. Diagnostic labels (pre-specified; computed for both models, primary = `tiny_transformer`)

For each model, compute seed means over the official held-out seeds:

- `near_std`, `near_cover` = mean final exact accuracy on `near`
- `extrap_std`, `extrap_cover` = mean final exact accuracy on `extrap`
- `near_gain` = mean paired `cover − std` on `near`

Pre-specified thresholds (semantics fixed before held-out):

- `near_gain_min = 0.20` (a substantial improvement in near-depth exact accuracy)
- `near_mastery = 0.80` (near-depth accuracy reaching a near-solved level)
- `extrap_mastery = 0.50` (depth-5 accuracy reaching majority exact accuracy)

Label rule:

- **`coverage_supported`** iff `near_gain ≥ 0.20` **and** `near_cover ≥ 0.80` **and** `extrap_cover ≥ 0.50`.
- **`coverage_partial`** iff the rule above fails but `near_gain ≥ 0.20`.
- **`coverage_not_supported`** otherwise.

These labels are diagnostic. Even `coverage_supported` would only mean that adding depths 3–4 at fixed budget substantially improved in-distribution near-depth performance and depth-5 extrapolation for these fixed conventional baselines in this toy task; it would **not** be a frontier, general capability, fast-learning, parameter-efficiency, or novelty claim. `coverage_partial` or `coverage_not_supported` is published as a negative/inconclusive result with the same prominence; no follow-up arm is invented after seeing held-out. Any further experiment would be a separate, newly pre-registered cycle stage.

## 7. Predictions / what would change interpretation

- If `near_gain ≥ 0.20` but mastery/extrapolation fails (`coverage_partial`), that supports data coverage as one contributor to the unseen-depth gap but shows coverage alone is insufficient at this budget.
- If `near_gain < 0.20` and/or mastery fails, coverage does not explain the Stage 0 depth gap under these conditions; candidates left for later work include architecture/inductive bias, optimization, or explicit systematicity mechanisms — none are tested here.

No thresholds will be added, removed, or reweighted after seeing the held-out result.

## 8. Development provenance and disclosures

- Stage 0 dev sanity ran on seeds 60–62 only (`results/fcll_stage0_dev.json`, commit `183bcf5`).
- The Stage 1 design and threshold definitions were fixed using dev seeds only; held-out seeds 761–765 were never generated, evaluated, or allowed to influence any value in this document.
- **Official dev diagnostic (seeds 60–62, dev only, reported before registration and not counted as held-out):** 12 isolated children completed (`results/fcll_stage1_dev.json`, runtime 168.5 s on the Windows laptop CPU). Both models label `coverage_not_supported`: `tiny_transformer` std near 0.156, cover near 0.302 (paired near gain +0.146), cover extrap 0.161, seen 0.906→0.833; `dense_mlp` std near 0.161, cover near 0.323 (near gain +0.161), cover extrap 0.130, seen 0.839→0.823. Thresholds were **not** changed after seeing these dev results.
- Diagnostic code added in this registration commit: `extrap_depth` split, `greedy_exact_accuracy`, `collect_encoder_representations`, `linear_probe_accuracy` (closed-form NumPy ridge), `unit_deletion_ablation`, and the runner `experiments/run_fcll_stage1.py`. Smoke tests 23/23 pass before commit.
- Timing/RSS from development runs are not used for claims. The held-out run records its own `environment` block and timing; energy remains `null`.

## 9. Held-out execution and output

After committing this document and code, run exactly once:

```powershell
python experiments/run_fcll_stage1.py heldout <protocol_commit_sha>
```

- Output: `results/fcll_stage1_results.json` and `results/fcll_stage1_heldout.log`.
- The runner spawns one fresh child process per `(arm, model, seed)` — 2 × 2 × 5 = 20 isolated children — and writes results only after all children complete.
- `protocol_commit` recorded in the JSON is the commit SHA containing this protocol and runner; the run command uses the repository at that commit (no post-registration code changes between commit and run).

## 10. Amendments

None at registration. Any post-registration bug fix or environment deviation must be recorded here with timestamp and reason before the held-out rerun.
