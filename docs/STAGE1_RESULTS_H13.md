# Cycle 4 Stage 1 — H13 GCPC results (pre-registered screen)

**Run date:** 2026-12-23. **Protocol:** [`docs/STAGE1_PROTOCOL_H13.md`](STAGE1_PROTOCOL_H13.md) (registered before any held-out run, protocol commit `3e35fe1`). **Dev tuning:** seeds 40–42, frozen in `results/h13_stage1_dev.json` (commit `bfdced8`). **Fresh held-out seeds:** 731–735, run once. **Raw results:** `results/h13_stage1_results.json`.

## Verdict

**`killed_stage1_resource_failed`** — H13 (Growing Compositional Program Circuit, GCPC v0.1) **passed all Stage 1A capability, anti-memorization, ablation, and novelty gates**, but **failed the pre-registered Stage 1B resource survival rule on one split (`unseen_pairs`)**. The strict 80% gate failed in all 9 splits (energy unmeasured; `training_examples`/`training_data_bytes` identical by protocol design; some timing axes above 0.20). Per the protocol, H13 is killed at Stage 1; no Stage 2, scaling, language/backend, or hardware work follows.

This is a narrow synthetic screen on a small constructed domain (RuleWorld), **not** a frontier/strong-AI result, **not** an 80% gate pass, and **not** evidence of open-ended creativity. No novelty claim is made. H05 RVSEE, H07 PREC, and H08 RHEM remain killed; FFL v0.1 remains exploratory tooling only.

## 1. Stage 1A — capability and anti-memorization (passed)

All thresholds were pre-registered absolute held-out means over seeds 731–735. Candidate = GCPC v0.1 (deterministic local routing/equality units; no gradients, no dense matmul). Baselines = dev-tuned dense MLP/GRU/tiny Transformer + exact/kNN memorizers.

### Execution (exact 4-token string accuracy, mean ± sd over 5 seeds)

| Split | GCPC | dense MLP | dense GRU | tiny Transformer | lookup_exact | kNN-1 | Best dense | Anti-mem margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `seen_primitives` (192) | 1.000 ± 0.000 | 0.807 ± 0.033 | 0.755 ± 0.057 | 0.951 ± 0.024 | 0.204 ± 0.027 | 0.310 ± 0.028 | 0.951 | n/a |
| `seen_pairs` (576) | 1.000 ± 0.000 | 0.774 ± 0.008 | 0.805 ± 0.031 | 0.899 ± 0.036 | 0.203 ± 0.012 | 0.285 ± 0.010 | 0.899 | n/a |
| `unseen_pairs` (576) | 1.000 ± 0.000 | 0.411 ± 0.040 | 0.255 ± 0.039 | 0.400 ± 0.062 | 0.005 ± 0.002 | 0.227 ± 0.020 | 0.411 | +0.773 |
| `triples` (576) | 1.000 ± 0.000 | 0.066 ± 0.017 | 0.055 ± 0.031 | 0.092 ± 0.024 | 0.005 ± 0.004 | 0.108 ± 0.015 | 0.092 | +0.892 |
| `length4` (384) | 1.000 ± 0.000 | 0.204 ± 0.040 | 0.202 ± 0.046 | 0.064 ± 0.012 | 0.005 ± 0.003 | 0.156 ± 0.032 | 0.204 | +0.844 |
| `length5` (384) | 1.000 ± 0.000 | 0.045 ± 0.019 | 0.056 ± 0.015 | 0.044 ± 0.024 | 0.005 ± 0.003 | 0.093 ± 0.011 | 0.056 | +0.907 |
| `renamed_unseen_pairs` (576) | 1.000 ± 0.000 | 0.407 ± 0.021 | 0.263 ± 0.025 | 0.403 ± 0.066 | 0.003 ± 0.002 | 0.231 ± 0.016 | 0.407 | +0.769 |

Gates: in-distribution fidelity 1.000/1.000 ≥ 0.99 **pass**; capability parity (candidate ≥ best dense − 0.01) **pass** on all 7 EXEC splits (candidate +0.049 to +0.950 above best dense); anti-memorization margin ≥ +0.10 **pass** on all 5 non-seen EXEC splits; renaming invariance (renamed ≥ unseen − 0.05) **pass** (1.000 vs 1.000).

### Generation (validity / novelty rate, mean over 5 seeds)

`gen_train` = 576 examples; test = 336 tasks each over 14 unseen net permutations × 24 distinct-token states.

| Split | GCPC validity | GCPC novelty | Best dense validity (gen_mlp) | gen_gru / gen_transformer | gen_lookup / gen_knn |
|---|---:|---:|---:|---:|---:|
| `gen_unseen` | 1.000 | 1.000 | 0.074 | 0.000 / 0.000 | 0.000 / 0.000 |
| `gen_renamed` | 1.000 | 1.000 | 0.074 | 0.000 / 0.000 | 0.000 / 0.000 |

Candidate mean generated length 2.929; exact shortest-reference match 1.000 (diagnostic). Novelty gates (novelty ≥ 0.50 and novelty ≥ validity − 0.01) **pass** on both splits. Mechanism caveat: GCPC generation is **fit-time enumeration** of all 9,330 programs of length 1–5 over the learned units (0.21–0.30 s, counted in training), storing a shortest-program table for the 24 distinct-token permutations (168 stored bytes/tokens, 681 update writes); test-time inference is a vectorized permutation lookup. It does not perform open-ended search or discover new concepts beyond the 24 permutations of this fixed domain.

### Causal ablations (held-out mean drops over 5 seeds)

| Ablation | Result | Gate | Verdict |
|---|---|---:|---|
| Unit deletion (identity replacement on probes containing op) | mean drop 0.873; per-op drops: rev 0.865, rotL 0.963, swap_adj 0.855, swap_ends 0.688, cond03 0.917, cond01 0.949; 6/6 ≥ 0.10 | mean ≥ 0.20 and ≥ 5/6 ≥ 0.10 | **pass** |
| No-growth (root leaves only, no equality split) | drop 0.124 ± 0.010 | ≥ 0.10 | **pass** |
| Composition-off (only first unit on length-2 pairs) | drop 0.920 ± 0.013 | ≥ 0.30 | **pass** |

Candidate learned units: ops 0–3 as leaf routing tables; op 4 split on `(0, 3)`; op 5 split on `(0, 1)` (same on all held-out seeds; 36 stored EXEC entries; 0 dense MACs).

## 2. Stage 1B — resource screen (failed on `unseen_pairs`)

Isolated child process per model × split × held-out seed; unmeasured warm-up then median of 3 timed trials; 5 ms RSS sampling; energy `null` (not instrumented on this CPU-only laptop). Primary comparator per split = best dense baseline (tie within 0.01 → lower model bytes). Ratios below are candidate / comparator on held-out mean vectors; lower is better. Timing limit 1.10; memory/model/logical limit 1.00; survival also requires one physical axis ≤ 1/1.5 = 0.667.

| Split | Comparator | Train wall | Infer wall | Train RSS | Params | Model bytes | Logical MACs | Update writes | Train examples / data | Survival |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `seen_primitives` | tiny_transformer | 0.0006 | 0.048 | 0.081 | 0.00052 | 0.00013 | 0 | 0.00012 | 1.00 / 1.00 | pass |
| `seen_pairs` | tiny_transformer | 0.0005 | 0.028 | 0.079 | 0.00052 | 0.00013 | 0 | 0.00012 | 1.00 / 1.00 | pass |
| `unseen_pairs` | dense_mlp | 0.0103 | **1.246** | 0.084 | 0.00413 | 0.00103 | 0 | 0.00096 | 1.00 / 1.00 | **fail** |
| `triples` | tiny_transformer | 0.0015 | 0.061 | 0.081 | 0.00196 | 0.00049 | 0 | 0.00091 | 1.00 / 1.00 | pass |
| `length4` | dense_mlp | 0.0063 | 0.727 | 0.084 | 0.00413 | 0.00103 | 0 | 0.00096 | 1.00 / 1.00 | pass |
| `length5` | dense_gru | 0.0013 | 0.226 | 0.083 | 0.00652 | 0.00163 | 0 | 0.00151 | 1.00 / 1.00 | pass |
| `renamed_unseen_pairs` | dense_mlp | 0.0118 | 0.429 | 0.084 | 0.00413 | 0.00103 | 0 | 0.00191 | 1.00 / 1.00 | pass |
| `gen_unseen` | gen_mlp | 0.495 | 0.384 | 0.077 | 0.0179 | 0.00448 | 0 | 0.00020 | 1.00 / 1.00 | pass |
| `gen_renamed` | gen_mlp | 0.508 | 0.367 | 0.084 | 0.0179 | 0.00448 | 0 | 0.00020 | 1.00 / 1.00 | pass |

**Why `unseen_pairs` failed.** Candidate inference wall mean was 3.142 µs/sample (sd 4.465) vs dense_mlp 2.522 µs (sd 0.186): ratio 1.246 > 1.10. Per-seed candidate inference walls were 1.163, 1.131, 1.140, 1.147, and **11.13 µs**; the fifth seed's three trials were 20.68, 7.18, and 11.13 µs, an obvious host-timing outlier relative to its other four seeds (all ~1.14 µs, faster than dense_mlp's 2.3–2.8 µs). No threshold was changed and no rerun was performed after seeing held-out results: the pre-registered mean-based rule fails, so the registered verdict is **killed**. A future pre-registered protocol could use robust aggregation (e.g., median over seeds/trials) or a dedicated host, with fresh seeds; this run cannot be re-interpreted as survival.

**Absolute examples (`unseen_pairs`):** candidate 36 stored bytes, 0 MACs, 8,013 logical writes, 0.015 s training wall, 38.7 MB peak RSS; dense_mlp 34,880 bytes, 8,720 parameters, 531.8M logical MACs, 8.37M update writes, 1.451 s training wall, 461.8 MB peak RSS. `gen_unseen`: candidate 168 bytes, 0 MACs, 681 logical writes, 0.227 s training wall, 35.4 MB peak RSS; gen_mlp 37,536 bytes, 3.38M writes, 0.459 s training wall, 460.5 MB peak RSS.

**Strict 80% gate:** `fail` in all 9 splits (`inference_wall`/`inference_cpu` over 0.20 in several splits; `training_wall`/`training_cpu` over 0.20 in the two generation splits; `training_examples` and `training_data_bytes` at 1.00 by protocol design; energy unmeasured blocks `pass`). Overall strict status: `fail`.

## 3. Interpretation and non-claims

- **Positive narrow signal (Stage 1A only):** on RuleWorld, GCPC v0.1 learned reusable local routing/equality primitives, composed them to 1.000 accuracy on unseen pairs, lengths 3–5, renamed tokens, and generated valid novel programs for all 336 held-out tasks, beating tuned dense baselines and memorizers by large margins; all three causal ablations passed. However, RuleWorld was constructed around position/equality structure that the fixed GCPC inductive bias matches exactly, and the candidate has no task-agnostic learning procedure outside this hand-designed unit family.
- **Kill reason:** the pre-registered resource survival rule failed on `unseen_pairs` because mean inference wall was 1.246× the comparator (driven by one timing outlier). Per protocol, H13 is killed at Stage 1; no Stage 2 or further investment.
- **No claims:** no frontier/strong-AI/80% claim; no novelty claim (compositional generalization, library learning, logic circuits, structural plasticity all have prior work); no creativity guarantee; no scale, language, backend, hardware, or release-tag action follows. Energy remains unmeasured (`null`).
- **Artifacts:** `results/h13_stage1_dev.json` (dev grid + frozen selections), `results/h13_stage1_results.json` (raw held-out records, ablations, resource vectors, gate reports, verdict). Code: `src/freefall_origin/ruleworld.py`, `gcpc.py`, `h13_baselines.py`, `experiments/run_h13_stage1.py`, tests in `tests/test_smoke.py` (16/16 pass).

## Reproduce

```powershell
python experiments/run_h13_stage1.py dev      # dev seeds 40-42 only (long CPU run)
python experiments/run_h13_stage1.py heldout  # held-out 731-735 once; writes results/h13_stage1_results.json
python tests/run_tests.py
```
