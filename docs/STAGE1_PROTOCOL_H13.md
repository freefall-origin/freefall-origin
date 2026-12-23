# Cycle 4 Stage 1 — pre-registered H13 GCPC screening protocol

**Registered:** 2026-12-23, before any H13 held-out run. This is the first protocol for **Cycle 4** and **H13 — Growing Compositional Program Circuit (GCPC)**. It preserves all Cycle 3 protocols/results unchanged. The plan note is in the vault (`H13_GCPC_PLAN.md`); this file is the authoritative pre-registration.

**Development seeds:** 40–42 only. **Fresh held-out seeds:** 731–735 (not used in Cycle 0–3; previous held-out ranges were 101–105, 301–305, 601–605, 701–705, 711–715, and 721–725). No H13 held-out run has been executed at registration time. Only a pre-registration sanity check of the single-primitive unit learner on dev seeds 40–42 was run (reported below); no full task, baseline, or held-out run was performed.

This is a **Stage 1 synthetic capability and anti-memorization screen**, not a frontier/strong-AI result and not an 80% gate pass. Energy remains unmeasured on the CPU-only Windows laptop, so a full gate can be at best `incomplete`. Passing this screen would only show that one specific sparse/compositional mechanism learns reusable synthetic rules and generates valid unseen compositions under the conditions below. It cannot guarantee creativity or general intelligence.

---

## 1. Scope and non-claims

The user direction for Cycle 4 is to test whether a system can **learn and compose reusable rules to produce new valid outputs**, not merely memorize training examples. H13 is the proposed mechanism: learn small local rule units, grow/prune structure by local error plus compression pressure, compose units into unseen programs, and generate outputs verified by an oracle against unseen target relations.

This protocol tests the smallest concrete instantiation of that idea:

- **RuleWorld**, a nonce-symbol string domain with six structural primitives, an exact left-to-right oracle, compositional and length extrapolation splits, a token-renaming invariance split, and an unseen-program generation task.
- **GCPC v0.1**, a deterministic, non-backpropagation circuit of sparse routing/decision units learned by local association votes, with equality-predicate growth and minimal-edge pruning, plus a composition controller for execution and program generation.
- **Tuned dense backpropagation baselines plus memorization baselines**, with matched data access and dev-only tuning.

Non-claims at registration:

- No novelty or ownership claim for GCPC. Compositional generalization, library learning/compression, structural plasticity, local learning, and differentiable logic circuits all have prior work (Section 2). A separate prior-art assessment is required before any novelty claim.
- No claim that RuleWorld measures open-ended creativity, natural-language reasoning, or general intelligence. Stage 1 is deliberately narrow and synthetic.
- No claim that H13 is tested or survived until `docs/STAGE1_RESULTS_H13.md` and raw results exist. H05, H07, and H08 remain killed; FFL v0.1 remains exploratory tooling only and is not expanded here.
- No 80% / frontier claim without broad capability parity, real hardware/energy measurement, and independent replication.

---

## 2. Prior-art context (metadata verified 2026-12-23)

These works are context and potential ingredients, not endorsements or proof that GCPC is new. Identifiers were checked through academic metadata lookups; a targeted prior-art review is still required before any novelty statement.

| Work | Identifier | Relevance |
|---|---|---|
| *Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks* | arXiv:1711.00350 | SCAN-style compositional split methodology |
| *COGS: A Compositional Generalization Challenge Based on Semantic Interpretation* | DOI 10.18653/v1/2020.emnlp-main.731 | Systematic compositional generalization benchmark |
| *Human-like systematic generalization through a meta-learning neural network* | DOI 10.1038/s41586-023-06668-3 | Meta-learning approach to systematic generalization |
| *DreamCoder: bootstrapping inductive program synthesis with wake-sleep library learning* | DOI 10.1145/3453483.3454080 | Library learning and compression for program synthesis |
| *Convolutional Differentiable Logic Gate Networks* | arXiv:2411.04732 | Learned logic-gate circuits as a prior-art comparator family |
| *Effective methods and framework for energy-based local learning of deep neural networks* | DOI 10.3389/frai.2025.1605706 | Local/energy-based learning context |
| *Self-motivated growing neural network for adaptive architecture via local structural plasticity* | DOI 10.1016/j.neucom.2026.134581; arXiv:2512.12713 | Structural growth/plasticity prior art |
| *Test-Time Training Done Right* | arXiv:2505.23884 (2025 preprint) | Test-time/adaptive computation context |

Stage 1 baselines do **not** include a differentiable logic-gate network implementation; it is deferred to a Stage 2 prior-art comparison if GCPC survives, rather than adding an unvalidated baseline now.

---

## 3. RuleWorld task family

### 3.1 States, primitives, oracle

States are strings `x = (x0, x1, x2, x3)` of length `n = 4` over the nonce alphabet `{0, 1, 2, 3}` (`V = 4`). The oracle applies a program `p = (p1, ..., pL)` **left to right**: start with `x`, replace it by `P_{p1}(x)`, then `P_{p2}(...)`, and so on. There are `M = 6` fixed primitives:

| ID | Name | Output `(y0, y1, y2, y3)` from `(x0, x1, x2, x3)` |
|---|---|---|
| 0 | `rev` | `(x3, x2, x1, x0)` |
| 1 | `rotL` | `(x1, x2, x3, x0)` |
| 2 | `swap_adj` | `(x1, x0, x3, x2)` |
| 3 | `swap_ends` | `(x3, x1, x2, x0)` |
| 4 | `cond_rev03_rotL` | if `x0 == x3` then `(x3, x2, x1, x0)` else `(x1, x2, x3, x0)` |
| 5 | `cond_rev01_rotL` | if `x0 == x1` then `(x3, x2, x1, x0)` else `(x1, x2, x3, x0)` |

All primitives depend only on positions and equality, so every primitive (and every composed program) commutes with a bijective renaming of alphabet symbols. This is what makes the renamed-token split a genuine invariance test rather than a new task.

### 3.2 Program split

There are `6` length-1 programs and `36` length-2 programs.

- **Training programs (24):** all 6 singles plus the 18 same-parity ordered pairs `{(i, j): i % 2 == j % 2}`.
- **Held-out pair programs (18):** the mixed-parity ordered pairs `{(i, j): i % 2 != j % 2}`. None appears in training. Every mixed-parity pair contains at least one conditional primitive (IDs 4 or 5).

No length-3, length-4, or length-5 program appears in training. Training uses 64 random states per training program: `24 × 64 = 1,536` examples per seed.

### 3.3 Seeds and RNG streams

- **Dev seeds:** 40, 41, 42. **Held-out seeds:** 731, 732, 733, 734, 735.
- RNGs are `np.random.default_rng(base + seed)` with new H13 bases:

| Purpose | Base |
|---|---:|
| Program sampling for length-3/4/5 test splits | `9_130_000` |
| Training inputs | `9_131_000` |
| `seen_primitives` inputs | `9_132_000` |
| `seen_pairs` inputs | `9_133_000` |
| `unseen_pairs` inputs | `9_134_000` |
| `triples` inputs | `9_135_000` |
| `length4` inputs | `9_136_000` |
| `length5` inputs | `9_137_000` |
| `renamed_unseen_pairs` inputs | `9_138_000` |
| Token bijection for `renamed_unseen_pairs` | `9_139_000` |
| Token bijection for `gen_renamed` | `9_140_000` |

Program sampling for a length-`L` split with `m` programs: draw `idx = rng.permutation(6**L)[:m]`, convert each index to a base-6 length-`L` tuple with the first operation most significant. Inputs for a split are drawn as `rng.integers(0, 4, size=(m, 4))` per program from that split's input RNG. A token bijection `rho` is `rng.permutation(4)`, applied elementwise to both input and output tokens. Seeds are never reused across dev/held-out or from earlier cycles.

### 3.4 Execution splits (7)

| Split | Programs × inputs | Examples | Role |
|---|---:|---:|---|
| `seen_primitives` | 6 singles × 32 | 192 | In-distribution sanity: learned primitives on fresh inputs |
| `seen_pairs` | 18 training pairs × 32 | 576 | In-distribution sanity: learned pair compositions on fresh inputs |
| `unseen_pairs` | 18 held-out pairs × 32 | 576 | Compositional split: unseen pairs, including conditional primitives |
| `triples` | 36 distinct length-3 programs × 16 | 576 | Unseen-depth composition |
| `length4` | 24 distinct length-4 programs × 16 | 384 | Length extrapolation beyond training max length 2 |
| `length5` | 24 distinct length-5 programs × 16 | 384 | Stronger length extrapolation |
| `renamed_unseen_pairs` | same 18 held-out pair types × 32 fresh inputs | 576 | Anti-memorization/renaming invariance: all input/output tokens mapped by `rho` |

No model receives the primitive definitions or oracle. Models receive only training examples `(program, x, y)` and the raw test inputs `(program, x)`.

### 3.5 Generation split (2)

- **`gen_train` (576 examples):** for each of the 24 training programs and each of the 24 distinct-token states `x` (the 24 permutations of `(0, 1, 2, 3)`), store `(x, y, program)` where `y = execute(program, x)`. All models train only on these 576 examples for the generation task; no model receives held-out relations.
- **`gen_unseen` (336 tasks):** let `P_train` be the set of net permutations on distinct-token states realized by the 24 training programs under the oracle (10 distinct permutations; use all 6 primitives as defined). Let `P_test` be the other 14 permutations of the 24. For every `pi in P_test` and every distinct-token state `x`, the task is `(x, y = pi(x))`. Each target relation is unseen: no training program realizes `pi` on distinct-token states. With the full primitive set, the unseen relations have shortest primitive programs of length 2 (3 permutations), length 3 (9 permutations), or length 4 (2 permutations). Search/generation is capped at length 5.
- **`gen_renamed` (336 tasks):** the same `gen_unseen` tasks with `rho` from base `9_140_000 + seed` applied to both `x` and `y`.

**Generation validity and novelty.** A generated output is a program `q = (q1, ..., qL)` with `1 <= L <= 5` (or a shorter decode terminated by EOS). It is **valid** iff applying the oracle left-to-right to `x` yields exactly `y`. It is **novel** iff valid and the exact tuple `q` is not one of the 24 training program tuples. Because test inputs have distinct tokens and every `pi in P_test` is outside `P_train`, any valid test program is automatically not a training program; novelty is still reported separately.

---

## 4. Candidate — GCPC v0.1

GCPC v0.1 is a deterministic, non-backpropagation mechanism. It must learn all rules from the training split only; primitive definitions above are not supplied to it.

### 4.1 Local rule units and local growth/pruning

For each primitive ID `p` observed in training, fit a rule unit on training examples whose program is `(p,)`:

1. **Local routing estimate `estimate_routing(E)`.** Given examples `E = {(x, y)}`, initialize an `n × n` vote table `V = 0`. For each example and each output position `u`, let `M = {i: x_i == y_u}`; if `M` is nonempty, add `1 / |M|` to `V[u, i]` for every `i in M`. For each row `u`, set `R[u] = argmax_i V[u, i]` (ties: lowest index; zero row: identity `u`). `R` is a sparse routing table with one integer input index per output position: `predict(R, x) = (x[R[0]], ..., x[R[n-1]])`.
2. **Root unit:** `R_root = estimate_routing(E)`, with empirical error `e_root = mean(predict(R_root, x) != y)`.
3. **Growth:** if `e_root > 0.02`, consider every equality predicate `q = (i, j)` with `0 <= i < j < 4`. Partition `E` into `E_eq = {x: x_i == x_j}` and `E_ne = E \ E_eq`; skip predicates with either side fewer than 4 examples. Estimate a leaf routing table on each side and compute the weighted error `e_split`. Select the predicate with lowest `e_split` (tie: lexicographically smallest `(i, j)`). Grow a depth-1 split `(q, R_eq, R_ne)` iff `e_root - e_split >= 0.02`; otherwise keep the single root leaf. Maximum tree depth is 1.
4. **Pruning / MDL minimality:** discard the vote tables after fitting. Keep exactly one routing edge per output position per leaf (n edges per leaf) and keep a split only if it passed the `0.02` error-reduction threshold. Final unit inference applies `R_eq` if `x_i == x_j`, else `R_ne`, or the single root `R`.
5. **Fixed hyperparameters:** `max_depth = 1`, `min_branch_examples = 4`, `mdl_gain_min = 0.02`, tie-break as above. There is no candidate hyperparameter grid and no tuning on held-out. If a primitive ID has no training single examples, its unit falls back to identity routing (should not occur).

### 4.2 Composition controller (execution)

For a program `(p1, ..., pL)` and state `x`, apply unit `p1`, then unit `p2`, ..., to the evolving state using the learned tree for each unit. This is the candidate execution prediction. It uses index routing and equality tests only (no dense matrix multiply, no gradients, no backpropagation).

### 4.3 Composition controller (generation)

For the generation task only, the candidate fits units on the single-op examples inside `gen_train` (24 distinct-token inputs per primitive). On distinct-token states all equality predicates are false; units therefore reduce to their `E_ne` root behavior, which is exactly the behavior required by the generation test. Then, as part of counted **training/fit time**, it compiles a smallest-program library:

- Enumerate all programs of length `1..5` in lexicographic order (`6^1 + ... + 6^5 = 9,330` programs; equivalently stop at 5); simulate each program with the learned units on the 24 distinct-token states; for each distinct resulting transformation (permutation) store the shortest program (tie: lexicographically first). Programs longer than 5 are never used.
- At inference, given distinct-token `(x, y)`, identify the unique position permutation mapping `x` to `y`, look up the stored program, and output it. Greedy/no search occurs at test time; generation inference is lookup plus output. The compiled library is counted in model bytes and in training wall time.

### 4.4 Pre-registration dev sanity (not a capability result)

Before registration, only the single-primitive unit learner was run on dev seeds 40–42 with the training input RNG base `9_131_000`: it recovered all six primitive behaviors with 0 training error on single-op examples, growing a depth-1 split for primitive 4 on predicate `(0, 3)` and for primitive 5 on predicate `(0, 1)`, and no split for primitives 0–3. No test split, baseline, generation task, or held-out seed has been run. This sanity check is not evidence for or against H13 capability.

### 4.5 Causal ablations (gates)

Ablations are evaluated on held-out seeds 731–735 after the full candidate is frozen:

- **Unit deletion:** for each primitive `p`, form the probe set of all examples in `unseen_pairs` and `triples` whose program contains `p`. Replace unit `p` by identity routing (no split) and recompute predictions. Gate: mean accuracy drop over all six `p` is at least **0.20** absolute, and at least **5 of 6** individual unit drops are at least **0.10** absolute.
- **No-growth:** replace every learned unit with its root leaf only (no equality splits) and evaluate on `unseen_pairs`. Gate: accuracy drop vs full candidate is at least **0.10** absolute.
- **Composition-off:** for length-2 `unseen_pairs`, apply only the first primitive unit to `x` and ignore the rest. Gate: accuracy drop vs full candidate is at least **0.30** absolute.

If any ablation gate fails, the candidate fails the capability stage even if predictive accuracy is high; this prevents a non-compositional or non-grown mechanism from passing under the GCPC label.

---

## 5. Baselines and dev-only tuning

All models receive the same raw training examples per task. No model receives the oracle, primitive table, held-out programs, or held-out relations. Neural baselines train on CPU with PyTorch, batch size 64, Adam, cross-entropy, 2 threads, and initialization/shuffling seeded by the run seed. Each baseline family is tuned **per split on dev seeds 40–42** (highest mean dev metric, tie-break lower dev cross-entropy), then the selected config is refit once per held-out seed. Candidate has no grid.

### 5.1 Execution baselines

- **`lookup_exact` (memorizer):** dictionary from exact `(program tuple, x tuple)` in the training split to `y`; unseen keys return the most frequent training-output state (tie: lexicographically smallest). No tuning.
- **`knn1` (memorizer):** 1-nearest-neighbour over one-hot `(padded program, state)` vectors using training examples; returns the neighbour's `y`. Ties: first in training order. No tuning.
- **`dense_mlp`:** input = 5 program slots each one-hot over 7 symbols (6 ops + PAD) concatenated with the 4×4 one-hot state = 51 dims; one hidden layer with ReLU; output 16 logits (4 positions × 4 tokens), sum of per-position cross-entropy. Grid: `hidden ∈ {64, 128}`, `lr ∈ {0.003, 0.01}`, `epochs ∈ {20, 40}` (8 configs).
- **`dense_gru`:** token IDs: ops 0–5, SEP=6, state tokens 7–10, PAD=11; input sequence `[program ops..., SEP, state tokens...]`; embedding dim 16; GRU hidden state at the last non-PAD token → linear to 16 logits. Grid: `hidden ∈ {32, 64}`, `lr ∈ {0.003, 0.01}`, `epochs ∈ {20, 40}` (8 configs).
- **`tiny_transformer`:** same token vocabulary; 2-layer Transformer encoder, d_model `∈ {32, 64}`, 2 heads, FFN width `2 × d_model`, max sequence length 12, mean-pool over non-PAD positions → linear to 16 logits. Grid: `d_model ∈ {32, 64}`, `lr ∈ {0.001, 0.003}`, `epochs ∈ {20, 40}` (8 configs).

### 5.2 Generation baselines

All generation baselines train only on `gen_train` (576 examples) and produce at most 5 program tokens, greedily decoded; EOS stops decoding.

- **`gen_lookup` (memorizer):** exact `(x, y)` training-pair dictionary; unseen pair returns the most frequent training program (tie: lexicographically first).
- **`gen_knn` (memorizer):** 1-nearest-neighbour over one-hot `(x, y)` vectors in `gen_train`; returns the neighbour's program.
- **`gen_mlp`:** input = one-hot `x` (16) + one-hot `y` (16) = 32; hidden layer size `∈ {64, 128}`, ReLU; output 5 slots × 8 tokens (ops 0–5, EOS=6, PAD=7), per-slot cross-entropy; training targets are program tokens followed by EOS and PAD padding. Grid: `hidden ∈ {64, 128}`, `lr ∈ {0.003, 0.01}`, `epochs ∈ {20, 40}` (8 configs).
- **`gen_gru`:** unified generation token IDs: ops 0–5, SEP=6, state tokens 7–10, EOS=11, BOS=12, PAD=13. Encoder GRU over `[x tokens..., SEP, y tokens...]` with hidden `∈ {64, 128}`; decoder GRU initialized from the encoder's final hidden state, consuming BOS then the previous emitted token and emitting ops 0–5 or EOS; teacher forcing in training, greedy in test. Grid: `hidden ∈ {64, 128}`, `lr ∈ {0.003, 0.01}`, `epochs ∈ {20, 40}` (8 configs).
- **`gen_transformer`:** same unified token IDs as `gen_gru`; decoder-only causal Transformer over `[BOS, x tokens..., SEP, y tokens..., SEP, program tokens..., EOS]`; 2 layers, d_model `∈ {32, 64}`, 2 heads, FFN width `2 × d_model`, max length 16; loss only on positions predicting program ops/EOS after the second SEP, with PAD masked. Grid: `d_model ∈ {32, 64}`, `lr ∈ {0.001, 0.003}`, `epochs ∈ {20, 40}` (8 configs). Greedy decoding up to 5 ops or EOS.

### 5.3 Metric definitions and primary comparators

- **EXEC primary metric:** exact 4-token string accuracy, mean ± sd over the five held-out seeds. Secondary: per-token accuracy, cross-entropy where applicable.
- **GEN primary metric:** validity rate (Section 3.5), mean ± sd over held-out seeds. Secondary: novelty rate, mean generated length, exact-program match against a shortest primitive program (diagnostic only), cross-entropy where applicable.
- **Primary capability comparator per split:** the trained dense baseline with the highest held-out mean metric (`dense_mlp`/`dense_gru`/`tiny_transformer` for EXEC; `gen_mlp`/`gen_gru`/`gen_transformer` for GEN). Tie within 0.01: use the tied comparator with lower mean `model_bytes`. Memorizers are not capability comparators; they are anti-memorization controls.

---

## 6. Decision rules (pre-registered)

All thresholds are absolute on held-out means over seeds 731–735. No threshold may be changed after seeing held-out results; any change requires a preserved amendment and fresh held-out seeds.

### 6.1 Stage 1A — capability and anti-memorization gate

All of the following must hold. Otherwise the verdict is **`killed_stage1_capability_failed`** with the failed criteria listed.

1. **In-distribution fidelity:** candidate mean accuracy ≥ **0.99** on `seen_primitives` and on `seen_pairs`.
2. **Capability parity (all 7 EXEC + 2 GEN splits):** candidate mean metric ≥ best trained dense baseline mean metric − **0.01** on every split (`seen_primitives`, `seen_pairs`, `unseen_pairs`, `triples`, `length4`, `length5`, `renamed_unseen_pairs`, `gen_unseen`, `gen_renamed`).
3. **Anti-memorization margin:** on every non-seen split (`unseen_pairs`, `triples`, `length4`, `length5`, `renamed_unseen_pairs`, `gen_unseen`, `gen_renamed`), candidate mean metric ≥ best memorizer (`lookup_exact`/`knn1` for EXEC, `gen_lookup`/`gen_knn` for GEN) mean metric + **0.10**.
4. **Renaming invariance:** candidate `renamed_unseen_pairs` mean accuracy ≥ candidate `unseen_pairs` mean accuracy − **0.05**.
5. **Causal ablations:** all three gates in Section 4.5 pass (unit deletion average/5-of-6, no-growth, composition-off).
6. **Generation novelty:** on `gen_unseen` and `gen_renamed`, candidate novelty rate ≥ **0.50** and novelty rate ≥ validity rate − **0.01** (the latter is expected to be equality by construction; it catches coding/accounting mistakes).

If Stage 1A fails, stop H13 at Stage 1; do not run Stage 1B or Stage 2 on this mechanism.

### 6.2 Stage 1B — resource screen (only if 1A passes)

Measure the full `resources.py` vector for candidate and the primary capability comparator on all nine splits × held-out seeds 731–735, in isolated child processes: 3 timed trials after an unmeasured warm-up (median + raw repeats), 5 ms RSS sampling, energy `null` with reason. Training timing includes all data loading/preprocessing, unit growth/vote updates, and (for `gen_*`) library compilation. Inference timing includes all raw-input preprocessing, execution/decoding/generation, and output formatting per sample.

**Resource survival rule (must hold on every one of the nine splits):**

- No measured axis worse than the comparator: timing axes (`training_wall_seconds`, `training_cpu_seconds`, `inference_wall_seconds_per_sample`, `inference_cpu_seconds_per_sample`) at most **1.10×** comparator; memory/model-size/logical axes (`training_peak_rss_bytes`, `inference_peak_rss_bytes`, `parameters`, `model_bytes`, `logical_forward_macs`, `logical_update_writes`, `training_examples`, `training_data_bytes`) at most **1.00×** comparator. If comparator value is zero and candidate is positive, that axis is worse.
- At least one measured physical axis among training wall, training CPU, training peak RSS, inference wall per sample, inference CPU per sample is **≥1.5× lower** than the comparator (ratio ≤ 0.6667).
- Capability parity from 1A still holds; energy is excluded from the "worse" check because it is unmeasured but is reported as blocking a full gate pass.

Also compute and report the full 80% gate per split with `evaluate_resource_gate(..., target_ratio=0.20, capability_ok=...)`: overall status is `fail` if any split fails the gate, `incomplete` if none fails but energy is unmeasured, and `pass` only if all axes including energy are measured and ≤0.20. On this laptop `pass` is not expected.

If any split fails the resource survival rule, the verdict is **`killed_stage1_resource_failed`**. If all pass, the verdict is **`survives_stage1_screen_energy_unmeasured`**. Survival is a narrow synthetic Stage 1 screen result only; it triggers a separate Stage 2 protocol with harder worlds and is not a frontier/80% claim.

---

## 7. Resource accounting details

- **Data access:** all models receive the same raw training split per task. `training_examples` and `training_data_bytes` count the raw task arrays seen (EXEC 1,536; GEN 576), identical across models; one-hot conversion is preprocessing, not extra data.
- **Dense baselines:** `parameters` = total trainable scalar parameters including embeddings and heads; `model_bytes = 4 × parameters`. `logical_forward_macs` = per-sample multiply-accumulates estimated from layer shapes (including encoder/decoder steps for generation). `logical_update_writes` = trainable parameter count × optimizer steps (one write per parameter per Adam step; moment buffers excluded and noted). Report full details in JSON notes.
- **GCPC candidate:** `parameters` = number of stored integer routing entries/predicate indices plus compiled program token entries for `gen_*`; `model_bytes` = actual serialized byte count using compact fixed-width integer arrays (one byte per index/token for this domain); Python object overhead is not counted in `model_bytes` but runtime RSS captures it. `logical_forward_macs = 0` (routing/index/equality operations only); disclose routing operations separately in notes. `logical_update_writes` = scalar vote increments during unit learning + routing/predicate writes + compiled program token writes for `gen_*`. All counts are written into the results JSON, not inferred after the fact.
- **Energy:** `training_energy_joules = null`, `inference_energy_joules = null`, reason `"energy not instrumented on this CPU-only platform"`. Missing/unmeasured axes are never treated as pass.
- **Shared host / timing:** record environment info via `resources.py`; use medians and raw repeats; note that shared-host timing noise and PyTorch-vs-NumPy runtime overhead are confounds.

---

## 8. Reporting, preservation, and amendments

- Write raw output to `results/h13_stage1_results.json` containing: protocol identifier/commit, dev grid selections, per-seed records, per-split summaries, tie-break/comparator selection, anti-memorization margins, renaming check, ablation results, resource vectors/ratios, full 80% gate reports, and final verdict.
- Write `docs/STAGE1_RESULTS_H13.md` (and vault copy), update `docs/RESULTS.md`, `docs/LIMITATIONS.md`, `docs/ROADMAP.md`, the vault notes, and the org profile honestly (including negative results and non-claims).
- Preserve this protocol, all Cycle 3 protocols/results, and any failed runs. Protocol amendments must be dated, list what changed and why, and use fresh held-out seeds if amended after any held-out inspection. No release tag is implied by this protocol or a Stage 1 screen.
- **Next implementation step (not yet done at registration):** implement `src/freefall_origin/ruleworld.py`, `gcpc` candidate/units, baselines and `experiments/run_h13_stage1.py`; add smoke tests; run only dev seeds 40–42 to freeze baseline configs; commit/push; then run fresh held-out 731–735 once and report.
