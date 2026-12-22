# Cycle 3 Stage 1 — pre-registered H08 RHEM screening protocol (amendment)

**Registered:** 2026-12-22, after H05/H07 were completed and published, and **before any H08 held-out run**. This file preserves `docs/STAGE1_PROTOCOL.md` unchanged and adds one new candidate screen (H08). Fresh held-out seeds 711–715 are used so H07's held-out seeds 701–705 are not reused. Development used seeds 0–2 only.

This is a **screening** stage under `docs/CYCLE3_PLAN.md`. A Stage 1 survivor is not evidence of frontier/strong-AI capability or of the 80% target. No new language/compiler is built here; that remains Stage 3.

## H08 — Resonant Holographic Event Memory (RHEM)

**Mechanism tested:** a fixed, physics/math-inspired phase-interference memory with sparse winner-take-all readout and no backpropagation or training scenes. Each sparse event is written into position-dependent oscillatory phases; the field is a linear superposition; recall is phase-conjugate matched filtering; cleanup is winner-take-all over sparse symbol codewords. Related prior art (holographic reduced representations, vector-symbolic architectures, phase coding) is acknowledged in `docs/REFERENCES.md` context; this screen tests this specific fixed mechanism, not ownership of the idea.

### Task and splits

PREC-1 exactly as H07 (`make_prec_task`): `C = 12` symbols as 4-of-64 sparse binary codewords; `L = 4` event steps, each an exact codeword; `delay = 8` blank steps; query = 4-dim one-hot position; target = codeword at queried position. 2,000 train / 400 test trials per seed.

- **Dev seeds:** 0–2 (development only).
- **Fresh held-out seeds:** 711–715 (report only). Seed formulas unchanged: codebook `9_070_000 + seed`, train trials `9_072_000 + seed`, test trials `9_073_000 + seed`.

### Candidate definition (fixed before held-out run)

- Candidate receives the task codebook `C` (12×64 float32) as the fixed symbol alphabet, exactly as H05 RVSEE did, and the `dense_mlp64_cb` baseline below also receives it. Raw baselines do not.
- **Phase banks:** `B = 4` independent banks of position phases `theta[b,t,j] ~ Uniform(0, 2*pi)`, drawn with `np.random.default_rng(9_080_000 + seed)`, shape `(B, L, D)` float32.
- **Phase correlation:** `W[t,q,j] = (1/B) * sum_b cos(theta[b,t,j] - theta[b,q,j])`, shape `(L,L,D)` float32.
- **Cleanup tensor precomputed at fit:** `K[t,q,s,c] = sum_j W[t,q,j] * C[s,j] * C[c,j]`, shape `(L,L,C,C)` float32. This is the holographic evidence for candidate symbol `c` given event `s` at step `t` and query position `q`.
- **Inference (timed on raw events and query):**
  1. Decode each exact codeword event to its symbol index by packing each 64-bit event with `np.packbits` to `uint64` and looking it up in the sorted codebook keys.
  2. Scores: `scores[c] = sum_t K[t,q,s_t,c]`, where `q = argmax(query)`.
  3. Winner-take-all cleanup: `pred = argmax_c scores[c]`; emit hard spike logits `16 * C[pred] - 8` (the 4 codeword bits get +8, all others −8).
- **Stored model:** `C` float32 (3,072 B) + `K` float32 (9,216 B) = **12,288 bytes**; **3,072 stored values** (zero fitted weights). `W` and `theta` are not stored after `K` is built.
- **Dev-only check (seeds 0–2):** `B = 4` gave exact held-out-style dev accuracy/F1 = 1.000 on 400 test trials/seed; `B = 1`/`B = 2` were lower (~0.97–0.99 F1). `B = 4` was selected on dev only; no held-out data was inspected before this registration. `K` lookup reproduces the same scores as the field formulation; only the fixed exact-codeword decode is used because PREC-1 events are exact codewords.

### Baselines and dev tuning (seeds 0–2)

Same grids, batch size 64, Adam/BCE, and selection rule as H07: select the config with highest mean dev top-4 F1 across seeds 0–2, tie-break lower dev BCE; refit the selected config per held-out seed.

- **`dense_mlp64`:** raw input = flattened 4×64 events + 4-dim query (260) → Linear 260→64 → ReLU → Linear 64→64 logits. Grid: lr ∈ {0.003, 0.01}, epochs ∈ {8, 16}.
- **`dense_mlp64_cb` (codebook-aware fairness baseline):** input = flattened `events @ C.T` (4×12 = 48) + query (4) = 52 → Linear 52→64 → ReLU → Linear 64→64 logits. The codebook similarity is computed **inside** the timed inference call from raw events and query (same access as RHEM). Same grid.
- **`dense_gru`:** input 64, `nn.GRU(64, hidden)` over 12 event/blank steps, last hidden state + 4-dim query → Linear(hidden+4→64) logits. Grid: hidden ∈ {32, 64}, lr ∈ {0.003, 0.01}, epochs ∈ {8, 16}.

### Metrics, comparator, and decision rule

- **Primary capability:** top-4 micro-F1 on the 64-bit sparse targets, mean ± sd over held-out seeds 711–715. Report exact pattern accuracy and BCE from emitted logits as secondary metrics.
- **Capability parity:** candidate mean F1 ≥ best tuned baseline mean F1 − 0.01 absolute. Failure kills the candidate regardless of resources.
- **Primary comparator:** baseline with best held-out mean F1; if baselines are tied within 0.01 F1, use the tied baseline with lower `model_bytes`. All baselines are reported in the full JSON.
- **Resources:** full `resources.py` vector in isolated child processes per model × held-out seed: 3 timed trials after unmeasured warm-up (median + raw repeats), 5 ms RSS sampling, training wall/CPU, training peak RSS, RSS delta, process working set, inference wall/CPU per sample, logical counters, parameters, model bytes, training examples/data bytes, energy `null` (not instrumented; blocks a full gate pass). Inference timing for every model includes all preprocessing from raw events/query (for `dense_mlp64_cb`, the `events @ C.T` projection; for RHEM, packing/decoding and score lookup).
- **Stage 1 survivor rule (same as original):** capability parity passes AND at least one measured physical axis (training wall, training CPU, training peak RSS, inference wall per sample, inference CPU per sample) shows ≥1.5× lower value than the primary comparator AND no measured axis is worse than the comparator by >10% for timing axes or >0% for memory/model-size/logical axes. Energy remains unmeasured, so gate status can be at best `incomplete`, never `pass`.
- If RHEM survives, it is explicitly **a narrow synthetic-task mechanism signal** requiring Stage 2 scaling/varied-task checks before any general claim. If it fails, record the negative result and do not start Stage 2/3 on it.

### Candidate logical accounting (pre-declared)

- `training_examples = 0`, `training_data_bytes = 0` (no training split read; codebook stored as part of model).
- `logical_forward_macs = 0`, `logical_update_writes = 0` (no data forward/backward and no fitted weight updates). Notes separately disclose fit synthesis cost: `B*L*L*D = 4,096` cosine evaluations plus `K` contraction over `L*L*C*C*D` terms; not counted as training-data MACs.
- `parameters = 3,072` stored float32 table values (`C` 768 + `K` 2,304); `model_bytes = 12,288` actual float32 bytes.
- Inference notes: per sample, exact key lookup (packed uint64, no dense multiply), `L` lookups of 12 scores summed, 12-way argmax, 64 logit emissions; exact-match decode is valid only because PREC-1 events are exact codewords.

### Reporting

Write `results/h08_rhem_results.json` (with config, dev selection grid, records, summary, paired ratios, gate report, verdict) and update `docs/STAGE1_RESULTS.md`, `docs/RESULTS.md`, `docs/LIMITATIONS.md`, `docs/ROADMAP.md`, `docs/CYCLE3_PLAN.md`, vault notes, and the org profile. Keep H05/H07 results and the original protocol intact. No new release tag is implied by a Stage 1 screen.
