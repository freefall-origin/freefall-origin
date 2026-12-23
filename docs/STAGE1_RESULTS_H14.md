# Cycle 5 Stage 1 — H14 LCC results (pre-registered screen)

**Run date:** 2026-12-23. **Protocol:** [`docs/STAGE1_PROTOCOL_H14.md`](STAGE1_PROTOCOL_H14.md) (registered before any held-out run, original commit `a01d290`; Amendment 1 reduced timed trials from 5 to 3 before any dev/held-out run, commit `8a262b7`; Amendment 2 disclosed a run-1 aggregation crash before any results file existed, commit `6e4bec2`). **Dev tuning:** seeds 50–52, frozen in `results/h14_stage1_dev.json` (commit `bf398d9`). **Fresh held-out seeds:** 741–745. **Raw results:** `results/h14_stage1_results.json`; held-out logs: `results/h14_stage1_heldout_run1_crash.log` (failed aggregation) and `results/h14_stage1_heldout_run2.log` (completed).

## Verdict

**`killed_stage1_resource_failed`** — H14 (Local Causal Circuit, LCC v0.1) **passed all Stage 1A capability, anti-memorization, renaming, ablation, and generation gates**, but **failed the pre-registered Stage 1B resource survival rule on 7 of 8 splits** (`unseen_graphs`, `deep_chains`, `unseen_queries`, `confounded`, `renamed_unseen`, `gen_unseen`, `gen_renamed`). On those splits the robust inference-wall ratio versus `dense_mlp` was **1.41–2.11×** (limit 1.10×). Only `seen_graphs` (comparator `dense_gru`) passed the survival rule. The strict 80% gate failed in all 8 splits. Per protocol, H14 is killed at Stage 1; no Stage 2, scaling, language/backend, or hardware work follows.

This is a narrow synthetic screen on a small constructed causal domain (CausalWorld), **not** a frontier/strong-AI result, **not** an 80% gate pass, and **not** evidence of open-ended creativity or novelty. Causal inference/SCMs/do-calculus have extensive prior work; no novelty claim is made. H05 RVSEE, H07 PREC, H08 RHEM, and H13 GCPC remain killed; FFL v0.1 remains exploratory tooling only.

## 1. Stage 1A — capability and anti-memorization (passed)

All thresholds were pre-registered absolute held-out means over seeds 741–745. Candidate = LCC v0.1 (Laplace-smoothed local type count tables, 22 float64 probabilities = 176 bytes; inference = vectorized truncated factorization with do-surgery; 0 dense MACs). Baselines = dev-tuned dense MLP/GRU/tiny Transformer plus exact and kNN-1 memorizers; dev selections frozen before held-out (`dense_mlp`: hidden 64, lr 0.003, 300 epochs; `dense_gru`: hidden 64, lr 0.003, 300 epochs; `tiny_transformer`: d_model 64, lr 0.003, 300 epochs; batch size 128, 1 CPU thread for timing children).

### Capability (`dist_acc` = fraction of queries with TV ≤ 0.05; mean ± sd over 5 held-out seeds)

| Split (queries) | LCC | dense_mlp | dense_gru | tiny_transformer | lookup_exact | kNN-1 | Best dense | Anti-mem margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seen_graphs` (480) | 1.000 ± 0.000 | 0.212 ± 0.013 | 0.489 ± 0.030 | 0.178 ± 0.076 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.489 | n/a |
| `unseen_graphs` (320) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.017 ± 0.013 | 0.000 | +0.983 |
| `deep_chains` (320) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.009 ± 0.006 | 0.000 | +0.991 |
| `unseen_queries` (640) | 1.000 ± 0.000 | 0.001 ± 0.001 | 0.000 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.001 | +1.000 |
| `confounded` (320) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.011 ± 0.005 | 0.000 | +0.989 |
| `renamed_unseen` (320) | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.013 ± 0.006 | 0.000 | +0.987 |

Gates: fidelity (`seen_graphs` 1.000 ≥ 0.95) **pass**; capability parity (candidate ≥ best dense − 0.01) **pass** on all 6 EXEC splits; anti-memorization margin ≥ +0.10 **pass** on all 5 non-seen EXEC splits (best memorizers 0.000–0.017); renaming invariance (renamed 1.000 vs unseen 1.000, tolerance 0.05) **pass**.

### Generation (mean ± sd over 5 seeds)

| Split | LCC `dist_acc` | LCC `validity_rate` | Best dense `dist_acc` | Gate |
|---|---:|---:|---:|---|
| `gen_unseen` | 1.000 ± 0.000 | 0.966 ± 0.001 | 0.000 | **pass** |
| `gen_renamed` | 1.000 ± 0.000 | 0.967 ± 0.000 | 0.000 | **pass** |

Generation metric = fraction of 64 samples per query (fixed RNG stream) with oracle probability ≥ 0.01; gate `dist_acc ≥ 0.95` and `validity_rate ≥ 0.80` on both splits. All generation queries are unseen SCMs/queries; no novelty claim is made.

### Causal ablations (held-out mean over 5 seeds)

| Ablation | Result | Gate | Verdict |
|---|---|---:|---|
| Unit deletion (each of 8 mechanism types set to 0.5 on `unseen_graphs`) | mean drop 0.4195; per-type drops: root_low 0.569, root_high 0.654, copy 0.522, not 0.565, and 0.304, or 0.305, xor 0.223, nand 0.215; 8/8 ≥ 0.10 | mean ≥ 0.20 and ≥ 5/8 ≥ 0.10 | **pass** |
| Composition-off (ignore edges; independent Bernoulli marginals per type, `unseen_graphs`) | `dist_acc` drop 0.995 (1.000 → 0.005); mean TV 0.00265 → 0.638 | drop ≥ 0.30 | **pass** |
| Conditioning instead of do-surgery (`confounded` split) | mean TV increase 0.2286; `dist_acc` drop 0.570 | TV increase ≥ 0.05 and `dist_acc` drop ≥ 0.10 | **pass** |

## 2. Stage 1B — resource screen (failed on 7 of 8 splits)

Isolated child process per model × split × held-out seed; 1 unmeasured warm-up + 3 timed trials (Amendment 1); per-seed timing = median of trials; across the 5 seeds, timing axes = median of the 5 seed values (pre-registered robust aggregation), non-timing axes = mean; 5 ms RSS sampling; energy `null` (not instrumented on this CPU-only laptop). Primary comparator per split = best dense baseline (ties within 0.01 of top → lower model bytes): `dense_gru` on `seen_graphs` (best dense 0.489; `dense_gru` 17,248 params / 68,992 bytes vs `dense_mlp` 11,104 / 44,416 but lower accuracy by >0.01), `dense_mlp` on the other 7 splits (best dense 0.000–0.001; all three dense families within tie tolerance, smallest `dense_mlp` selected). Ratios below are candidate / comparator; lower is better. Timing limit 1.10; memory/model/logical limit 1.00; survival also requires ≥1 physical axis ≤ 1/1.5 = 0.6667.

| Split | Comparator | Train wall (robust) | Infer wall (robust) | Train RSS | Params | Model bytes | Logical MACs | Update writes | Train examples / data | Survival |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `seen_graphs` | dense_gru | 0.0022 | 0.4762 | 0.0850 | 0.00128 | 0.00255 | 0 | 0.01546 | 400 / 4.57 | pass |
| `unseen_graphs` | dense_mlp | 0.0062 | **1.5706** | 0.0866 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `deep_chains` | dense_mlp | 0.0067 | **1.5942** | 0.0864 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `unseen_queries` | dense_mlp | 0.0069 | **2.1100** | 0.0877 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `confounded` | dense_mlp | 0.0061 | **1.5135** | 0.0867 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `renamed_unseen` | dense_mlp | 0.0070 | **1.5342** | 0.0864 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `gen_unseen` | dense_mlp | 0.0066 | **1.4062** | 0.0864 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |
| `gen_renamed` | dense_mlp | 0.0064 | **1.5804** | 0.0865 | 0.00198 | 0.00396 | 0 | 0.02402 | 400 / 4.70 | **fail** |

**Why the 7 splits failed.** Candidate inference wall (`inference_wall_seconds_per_sample`, robust median aggregation) was 1.41–2.11× the comparator `dense_mlp` (limit 1.10×). Absolute values are tiny and noisy: on `unseen_graphs`, mean inference wall was ~5.0 µs/sample (per-seed 5.00, 4.63, 4.86, 5.28, 4.19 µs) vs `dense_mlp` ~3.2 µs/sample (per-seed 2.96, 3.01, 3.37, 3.48, 3.09 µs), measured over 320-query batches (~1.5 ms vs ~1.0 ms per trial). The pre-registered rule uses ratios with no minimum absolute magnitude, and the timing was quantized at microsecond scale; nevertheless the registered verdict is **killed**. No threshold was changed, and the run was not repeated after seeing results.

**Large reductions on other axes (failed to save survival because any timing axis >1.10 fails).** On `unseen_graphs`: training wall 0.0136 s mean vs 2.081 s (ratio 0.0065); training peak RSS ~39.9 MB vs ~460.8 MB (0.0866); parameters 22 vs 11,104 (0.00198); model bytes 176 vs 44,416 (0.00396); logical forward MACs 0 vs 10,944; logical update writes 960,022 vs 39,974,400 (0.0240); training examples 192,000 vs 480 (400× **more**), training data bytes 965,760 vs 205,440 (4.70× **more**). The candidate's 22 stored probabilities and 0 dense MACs are real, but its per-query Python/NumPy factorization takes ~1.5× longer in wall time than a batched tiny MLP forward pass over the same queries.

**Run-1 execution bug (disclosed in Amendment 2).** The first held-out execution completed all Stage 1A records and all 80 Stage 1B isolated resource children, then crashed in post-measurement aggregation with `KeyError: 'gen_unseen'` because the verdict loop looked up the EXEC-only Stage 1A parity dict for the two GEN splits; no results file was written. The fix made GEN `capability_ok` use the pre-registered generation gate; no data, seeds, splits, dev selections, thresholds, or decision rules changed. The full held-out run was executed again after the fix; its raw log is `results/h14_stage1_heldout_run2.log`, and the crash log is preserved at `results/h14_stage1_heldout_run1_crash.log`.

**Strict 80% gate:** `fail` in all 8 splits (`inference_wall_seconds_per_sample` above target 0.20 everywhere — 0.476 on `seen_graphs`, >1.4 on the others; `inference_cpu_seconds_per_sample` ratio 1.00 because CPU timer resolution on Windows yielded 0.0 for both models at per-sample scale; `training_examples` 400× and `training_data_bytes` 4.57–4.70× above target; energy unmeasured blocks `pass`). Overall strict status: `fail`.

## 3. Interpretation and non-claims

- **Positive narrow signal (Stage 1A only):** on CausalWorld, LCC v0.1 recovered the true mechanism structure well enough to achieve `dist_acc = 1.000` on all 8 held-out splits (seen/unseen graphs, depth-4 chains, double interventions, confounded queries, renamed variables, and both generation splits with validity ~0.966–0.967), while dev-tuned dense baselines reached only 0.000–0.489 on seen and ≤0.001 on non-seen splits, memorizers failed non-seen splits, and all three pre-registered causal ablations passed. `mean_tv` was ~0.002–0.003 per split. This is a constructed synthetic domain whose graphs are exactly the assumed local-SCM family; it is not broad capability.
- **Kill reason:** the pre-registered Stage 1B resource survival rule requires every timing axis ≤1.10× comparator on every split; the candidate's vectorized 32-state factorization was 1.41–2.11× slower per query in wall time than the batched `dense_mlp` baseline on 7 splits (microsecond-scale timings), so H14 is killed at Stage 1. Large gains on training wall, RSS, model bytes, parameters, and logical counts did not override this pre-registered rule.
- **No claims:** no frontier/strong-AI/80% claim; no novelty claim (causal inference, SCMs, do-calculus, and local count tables are established prior art); no creativity guarantee; no scale, language, backend, hardware, or release-tag action follows. Energy remains unmeasured (`null`).
- **Artifacts:** `results/h14_stage1_dev.json` (dev grid + frozen selections), `results/h14_stage1_results.json` (raw held-out records, ablations, resource vectors/trials, gate reports, verdict); logs `results/h14_stage1_heldout_run1_crash.log`, `results/h14_stage1_heldout_run2.log`. Code: `src/freefall_origin/causalworld.py`, `lcc.py`, `h14_baselines.py`, `experiments/run_h14_stage1.py`; smoke tests in `tests/test_smoke.py` (19/19 pass).

## Reproduce

```powershell
python experiments/run_h14_stage1.py dev      # dev seeds 50-52 only; writes results/h14_stage1_dev.json
python experiments/run_h14_stage1.py heldout  # held-out 741-745; writes results/h14_stage1_results.json
python tests/run_tests.py
```
