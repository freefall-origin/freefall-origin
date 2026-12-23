# Cycle 5 Stage 1 — pre-registered H14 LCC screening protocol

**Registered:** 2026-12-23, before any H14 held-out run. This is the first protocol for **Cycle 5** and **H14 — Local Causal Circuit (LCC)**. It preserves all Cycle 0–4 protocols/results; H13 GCPC remains killed at Stage 1B and is not reinterpreted.

**Development seeds:** 50–52 only. **Fresh held-out seeds:** **741–745** (not used in any earlier cycle; previous held-out ranges were 101–105, 301–305, 601–605, 701–705, 711–715, 721–725, 731–735). No H14 held-out run existed when this protocol was registered.

## 1. Scope and non-claims

This is a **Stage 1 synthetic capability, anti-memorization, and resource screen** on a small constructed causal domain (**CausalWorld**), not a frontier/strong-AI result and not an 80% gate pass. Energy is unmeasured on the CPU-only Windows laptop, so a full gate can at most be `incomplete`, never `pass`. No novelty, creativity, or general-intelligence claim is made; causal inference, structural causal models (SCMs), and do-calculus have extensive prior work.

## 2. Prior-art context (metadata verified 2026-12-23)

- Pearl (1995), *Causal diagrams for empirical research*, Biometrika 82(4):669–688, DOI `10.1093/biomet/82.4.669`.
- Pearl (2009), *Causal inference in statistics: An overview*, Statistics Surveys 3:96–146, DOI `10.1214/09-SS057`.
- Schölkopf et al. (2021), *Toward Causal Representation Learning*, Proceedings of the IEEE 109(5):612–634, DOI `10.1109/JPROC.2021.3058954`.

These establish prior art for SCMs, interventions/do-calculus, and causal representation learning; they are not a novelty proof or endorsement.

## 3. CausalWorld task family

### 3.1 Variables, mechanisms, noise

- **Variables:** `n = 5` binary variables `V = {0,1,2,3,4}`; a full assignment has `2^5 = 32` states.
- **Mechanism type library (8 types):**
  - roots (in-degree 0): `root_low` with `P(X=1)=0.20`, `root_high` with `P(X=1)=0.80`;
  - unary (in-degree 1): `copy` (`f(x)=x`), `not` (`f(x)=1-x`);
  - binary (in-degree 2): `and`, `or`, `xor`, `nand`.
- **Noise:** each non-root node outputs `f(parents)` flipped independently with probability `eps = 0.05`. Root values are drawn i.i.d. Bernoulli with the root's probability. All conditional distributions are positive.
- **Oracle:** exact interventional distribution `p*` over all 32 assignments under any intervention set `do(X_j = v)` (size 1 training; size 1 or 2 test) by enumerating all 32 states and the truncated factorization `1[x_S = do] * prod_{i not in S} P(x_i | type_i, x_parents)`.

### 3.2 Graph generation

- Sample a random topological order (permutation of 0..4). In order, the first node is a root; later nodes are root with probability 0.15, unary with probability 0.35, or binary with probability 0.50 (binary only if at least two earlier nodes exist, else unary/root renormalized). Mechanism type is uniform among compatible types. Parent(s) are chosen uniformly among earlier nodes.
- **Depth constraint:** training graphs, `unseen_graphs`, `unseen_queries`, `confounded`, and `renamed_unseen` have maximum directed path length ≤ 3 edges (rejection sampling).
- **Deep chains:** `deep_chains` uses explicit 5-node chains (depth 4): each non-root node has exactly the previous chain node as parent and a uniform unary type; the root gets a uniform root type.
- **Renaming:** a fresh `renamed` split applies a uniform random permutation `rho` of variable labels (consistently relabeling graph adjacency, node types, queries, and distribution bit order).

### 3.3 Seeds and RNG streams

- **Dev seeds:** 50, 51, 52. **Held-out seeds:** 741, 742, 743, 744, 745.
- RNGs are `np.random.default_rng(base + seed)` with new H14 bases starting at `9_200_000` (sub-stream bases fixed in `causalworld.py`: training graphs `9_200_000`, training samples `9_201_000`, each eval split `9_202_000`–`9_209_000`, deep chains `9_210_000`, confounded filter `9_211_000`, renaming `9_212_000`).
- Each seed generates its own training graphs/types and observational samples; baselines are initialized with `torch.manual_seed(seed)` per model.

### 3.4 Training data per seed

- **48 training SCMs** (graph + types) per seed. For each, draw **M = 4,000** i.i.d. observational samples (192,000 samples total; 5 binary values per sample).
- **Candidate LCC** receives the training graphs/types and these observational samples only.
- **Supervised baselines** receive, for the same 48 training SCMs, all **10 single-variable interventions** `do(X_j = v)` (`j in 0..4`, `v in {0,1}`) with exact oracle interventional distributions as soft targets: 480 query examples per seed. Baselines do **not** receive observational samples. Candidate does not use query-answer labels. Both see the same underlying training SCMs; baselines receive stronger direct supervision.

### 3.5 Execution splits (6)

| Split | Graphs/queries per seed | Queries | Purpose |
|---|---:|---:|---|
| `seen_graphs` | same 48 training SCMs | 480 | In-distribution fidelity (memorizers can match) |
| `unseen_graphs` | 32 fresh graphs, depth ≤3 | 320 | Compositional/structural generalization; anti-memorization |
| `deep_chains` | 32 fresh 5-node chains, depth 4 | 320 | Depth generalization beyond training depth ≤3 |
| `unseen_queries` | 32 fresh graphs × 20 random double interventions `do(X_i=a, X_j=b)` | 640 | Composition of two interventions never seen in training |
| `confounded` | 32 fresh graphs filtered so at least one single query has `max_v |P_obs(Y=1|X_j=v) - P*(Y=1|do(X_j=v))| >= 0.20` | 320 | Tests intervention (do-surgery) vs conditioning |
| `renamed_unseen` | 32 fresh graphs with random variable-label permutation | 320 | Renaming invariance |

Fresh splits exclude any (directed edge set, type assignment) pair appearing in training. Eval graph/query generation uses split-specific RNG streams independent of the training stream.

### 3.6 Generation splits (2)

- `gen_unseen`: 32 fresh unseen graphs × 10 single interventions = 320 queries; output is the full 32-state interventional distribution.
- `gen_renamed`: same with random variable-label permutation.
- **Metrics:** `tv_distance = 0.5*sum_x |q(x) - p*(x)|` (lower better); `dist_acc` = fraction of queries with `tv_distance <= 0.05`; `validity_rate` = fraction of `K = 64` sampled assignments from `q` (per query, fixed RNG stream) with `p*(x) >= 0.01`. All generation queries are unseen SCMs/queries; no separate novelty claim is made.

## 4. Candidate — LCC v0.1

### 4.1 Local learning (no backprop, no dense matmul)

- For each mechanism type `t`, maintain count table `N_t[pa]` and positive-count table `N1_t[pa]` over parent-value configurations `pa` (root: 1 cell; unary: 2; binary: 4).
- Pool all nodes of type `t` across the 48 training SCMs and their 4,000 observational samples each. Estimate `P_hat(X_i=1 | t, pa) = (N1_t[pa] + 1) / (N_t[pa] + 2)` (Laplace `alpha=1`).
- Store 22 probability scalars total (2 root + 2×2 unary + 4×4 binary), float64 (176 bytes).
- **Logical update writes** = count increments during fit (48 × 5 × 4,000 = 960,000) plus 22 final table writes.

### 4.2 Composition / inference

- For a query `(graph, types, intervention list)`, compute the full 32-state interventional distribution by the truncated factorization using the learned local tables: for intervened variables multiply by the indicator mask `1[x_j = v]` (do-surgery); for non-intervened variable `i` multiply by `P_hat(x_i | t_i, x_parents)`.
- Vectorized NumPy over query batches; no dense multiply-accumulates are counted (`logical_forward_macs = 0`).
- For EXEC, `dist_acc` uses the full 32-state distribution TV ≤ 0.05; mean TV is secondary.

### 4.3 Causal ablations (gates, evaluated on held-out 741–745)

1. **Unit deletion:** for each of the 8 mechanism types in turn, replace its learned table with uniform `0.5` for every parent config; measure `dist_acc` drop of the ablated candidate vs full candidate on `unseen_graphs` (held-out mean). Gate: mean drop over 8 types `>= 0.20` **and** at least 5/8 types have drop `>= 0.10`.
2. **Composition-off:** ignore all graph edges; treat every node as an independent root using its pooled marginal `P(X_i=1)` (estimated from training observations per type/parent-marginal); measure `dist_acc` drop on `unseen_graphs`. Gate: mean drop `>= 0.30`.
3. **No-do-surgery (conditioning):** compute `P_obs(V | X_j=v)` from the learned tables (Bayes conditioning on the intervened variable) instead of the truncated factorization; compare with do-surgery on `confounded`. Gate: mean TV increase `>= 0.05` **and** `dist_acc` drop `>= 0.10`.

If any ablation gate fails, the candidate fails Stage 1A even if accuracy is high.

## 5. Baselines, dev tuning, metrics

- **Dense baselines (per split type; same architecture for all splits):** `dense_mlp` (flattened adjacency `5×5` + type one-hots `5×8` + intervention matrix `5×2` = 75 inputs, hidden 64-64 ReLU, 32 softmax outputs); `dense_gru` (sequence of 5 node tokens [adjacency row 5 + type one-hot 8] + 1 query token [10 intervention bits + 3 zeros], hidden 64, 32 outputs); `tiny_transformer` (same 6 tokens, d_model 32, 1 layer, 2 heads, FF 64, mean-pool → 32 outputs). Trained with soft-target cross-entropy and Adam on the 480 training queries per seed.
- **Memorizers:** `lookup_exact` (exact key of rounded adjacency, types, query → mean stored target; unseen key → mean training target); `knn1` (Euclidean nearest neighbor on the 75-dim MLP input → stored target).
- **Dev tuning:** only seeds 50–52; small grid over learning rate {1e-3, 3e-3}, hidden size {32, 64}, epochs {100, 300} for dense baselines (same selected config family per architecture); memorizers have no tuning. Selected configs are frozen before held-out and stored in `results/h14_stage1_dev.json`.
- **Metric:** `dist_acc` = fraction of queries with `TV(q, p*) <= 0.05`; secondary `mean_tv`. Held-out values are means over seeds 741–745 (and SD).
- **Primary capability comparator per split:** the trained dense baseline with the highest held-out mean `dist_acc` (ties within 0.01 → lower model bytes). Memorizers are used only for anti-memorization margins.

## 6. Decision rules (pre-registered)

### 6.1 Stage 1A — capability, anti-memorization, ablations

All must hold; otherwise verdict **`killed_stage1_capability_failed`** with failed criteria listed:

1. **Fidelity:** candidate `dist_acc >= 0.95` on `seen_graphs`.
2. **Capability parity:** candidate `dist_acc >= best_dense_dist_acc - 0.01` on every one of the 6 EXEC splits.
3. **Anti-memorization margin:** on every non-seen EXEC split (`unseen_graphs`, `deep_chains`, `unseen_queries`, `confounded`, `renamed_unseen`), candidate `dist_acc - max(lookup_exact, knn1) >= 0.10`.
4. **Renaming invariance:** candidate `dist_acc` on `renamed_unseen >= unseen_graphs - 0.05`.
5. **Causal ablations:** all three gates in Section 4.3 pass.
6. **Generation:** on both `gen_unseen` and `gen_renamed`, candidate `dist_acc >= 0.95` and `validity_rate >= 0.80`.

### 6.2 Stage 1B — resource screen (only if 1A passes)

Measure the full `resources.py` vector for candidate and the primary capability comparator on all **8 splits** (6 EXEC + 2 GEN) × held-out seeds 741–745 in isolated child processes: 1 unmeasured warm-up + **3 timed trials** (record all repeats), 5 ms RSS sampling, energy `null` with reason `"energy not instrumented on this CPU-only platform"`.

**Robust pre-registered aggregation:** per (model, split, seed), each timing axis = **median of the 3 timed trials**; across the 5 seeds, timing axes = **median of the 5 seed values**; non-timing axes (peak RSS, parameters, model bytes, logical MACs/writes, training examples/data bytes) = mean across seeds. Raw trials, per-seed medians, means, and SDs are all reported.

**Resource survival rule (must hold on every one of the 8 splits):**

- No measured axis worse than the comparator: timing axes (`training_wall_seconds`, `training_cpu_seconds`, `inference_wall_seconds_per_sample`, `inference_cpu_seconds_per_sample`) at most **1.10×** comparator; memory/model-size/logical axes (`training_peak_rss_bytes`, `inference_peak_rss_bytes`, `parameters`, `model_bytes`, `logical_forward_macs`, `logical_update_writes`) at most **1.00×** comparator.
- At least one measured physical axis among training wall, training CPU, training peak RSS, inference wall per sample, inference CPU per sample is **≥1.5× lower** than the comparator (ratio ≤ 0.6667).
- Capability parity from 1A still holds; energy is excluded from the "worse" check because unmeasured, but reported as blocking a full gate pass.

Also compute and report the full 80% gate per split with `evaluate_resource_gate(..., target_ratio=0.20, capability_ok=...)` on held-out mean vectors: overall `fail` if any split fails, `incomplete` if none fails but energy unmeasured, `pass` only if all axes pass (cannot happen with energy `null`).

If any split fails the survival rule, verdict **`killed_stage1_resource_failed`**. If all pass, verdict **`survives_stage1_screen_energy_unmeasured`**. Survival is a narrow synthetic Stage 1 screen result only; it does not trigger automatic Stage 2 work.

## 7. Resource accounting details

- **Training data:** candidate sees 48×4,000 = 192,000 observational samples per seed (input only); supervised baselines see 480 query examples per seed (input + 32-dim target). `training_examples` and `training_data_bytes` are counted per model from what it actually consumes; they are not equal by design in H14.
- **Dense baselines:** `parameters` = total trainable scalar parameters; `model_bytes = 4 × parameters`; `logical_forward_macs` = per-sample multiply-accumulates estimated from layer shapes (matmuls in linear/conv/attention/GRU layers counted; elementwise ops not); `logical_update_writes` = optimizer parameter writes during training (Adam updates including moments where used; counted from actual steps × parameters × 3).
- **LCC candidate:** `parameters` = 22 stored probability scalars; `model_bytes` = actual serialized byte count (22 float64 = 176 bytes); `logical_forward_macs = 0`; `logical_update_writes` = 960,000 count increments + 22 final table writes. Training wall includes only table counting (observational sample generation is dataset construction, excluded for all models).
- **Energy:** `training_energy_joules = null`, `inference_energy_joules = null`, reason `"energy not instrumented on this CPU-only platform"`; missing axes are never treated as pass.
- **Timing confounds:** shared host, PyTorch vs NumPy overhead, Windows `process_time()` ~15.6 ms granularity (CPU times often zero); robust median aggregation is pre-registered to reduce single-outlier sensitivity and raw means are still reported.

## 8. Reporting, preservation, amendments

- Raw output to `results/h14_stage1_results.json`: protocol identifier/commit, dev grid selections, per-seed records, per-split summaries, comparator selection, anti-memorization margins, renaming check, ablation results, resource vectors/trials, strict gate reports, verdict.
- Write `docs/STAGE1_RESULTS_H14.md` (and vault copy), update `docs/RESULTS.md`, `docs/LIMITATIONS.md`, `docs/ROADMAP.md`, vault notes, and org profile honestly including negative results and non-claims.
- Preserve this protocol and all earlier protocols/results. Protocol amendments must be dated, list what changed and why, and use fresh held-out seeds if amended after any held-out inspection. No release tag is implied.
- **Next implementation step (not yet done at registration):** implement `src/freefall_origin/causalworld.py`, `lcc.py`, `h14_baselines.py`, `experiments/run_h14_stage1.py`, and smoke tests; run dev seeds 50–52 only; commit/push; then run fresh held-out 741–745 once and report honestly.

## 9. Amendments

- **Amendment 1 (2026-12-23, before any dev or held-out run):** timed trials reduced from 5 to **3** (still 1 unmeasured warm-up + 3 timed trials) for runtime feasibility of isolated dense-baseline children on the CPU-only host. Per-seed timing remains median of trials; survival timing aggregation remains median across the 5 held-out seeds. No data, dev selection, or held-out result existed at amendment time; seeds, splits, baselines, thresholds, and gates are unchanged.
- **Amendment 2 (2026-12-23, execution-bug disclosure, before the held-out results file existed):** the first held-out execution completed all Stage 1A capability records and all 80 Stage 1B isolated resource children, then crashed in post-measurement aggregation with `KeyError: 'gen_unseen'` because the Stage 1B verdict loop looked up the EXEC-only `parity` dict for the 2 GEN splits (log preserved at `results/h14_stage1_heldout_run1_crash.log`; no `results/h14_stage1_results.json` was written). Fix: on the 2 GEN splits, `capability_ok` uses the pre-registered Stage 1A generation gate (`dist_acc >= 0.95` and `validity_rate >= 0.80`); on the 6 EXEC splits it still uses Stage 1A capability parity. No data, seeds, splits, dev selections, baselines, thresholds, gates, or decision rules were changed. The full held-out run was executed again after the fix; the bug is disclosed because run 1 printed per-child capability/resource lines before crashing.
