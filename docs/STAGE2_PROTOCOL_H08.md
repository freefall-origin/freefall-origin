# Cycle 3 Stage 2 — pre-registered H08 RHEM-F screening protocol

**Registered:** 2026-12-23, before any Stage 2 held-out run. This file preserves `docs/STAGE1_PROTOCOL.md`, `docs/STAGE1_PROTOCOL_H08.md`, and `docs/STAGE1_RESULTS.md` unchanged and extends H08 RHEM to a Stage 2 capability screen. Development used seeds 30–32 only; fresh held-out seeds are 721–725 (Stage 1 used 0–2 and 701–705 / 711–715).

This is a **Stage 2 capability/stress screen** under `docs/CYCLE3_PLAN.md`, not a frontier/strong-AI result and not a full 80% gate pass. Energy remains unmeasured on this CPU-only laptop. Language/compiler work is tracked separately as an exploratory Stage 3 enabler (`docs/STAGE3_LANGUAGE_PLAN.md`); RHEM Stage 2 survival alone does not enable or justify a language/compiler resource claim.

## Candidate — RHEM-F (field-readout Resonant Holographic Event Memory)

Stage 1 RHEM required exact 4-of-64 event codewords and decoded them by exact packed-uint64 key lookup (`x_t = C[s_t]`), so it could not accept noisy/partial or irregular-timing events. RHEM-F keeps the Stage 1 physics/math mechanism but replaces the exact-key shortcut with the field readout it was algebraically equivalent to on exact codewords:

- **Phase banks:** `B = 4` independent banks `theta[b, t, j] ~ Uniform(0, 2*pi)` over the `T` slots and `D` code dimensions, drawn with `np.random.default_rng(9_180_000 + seed)`, shape `(B, T, D)` float32. (New Stage 2 seed base; Stage 1 used `9_080_000 + seed`.)
- **Phase correlation (stored):** `W[t, q, j] = (1/B) * sum_b cos(theta[b, t, j] - theta[b, q, j])`, shape `(T, T, D)` float32. `theta` is discarded after synthesis.
- **Model tables (stored):** `C` float32 `(C, D)` codebook + `W` float32 `(T, T, D)`; `parameters = C*D + T*T*D`; `model_bytes = 4 * parameters`. For S0 (`C=12, D=64, T=4`): `parameters = 1,792`, `model_bytes = 7,168` (smaller than Stage 1's 12,288 because `W` replaces `K`).
- **Inference (timed on raw events and query):**
  1. `q = argmax(query)` (one-hot query selects the slot index 0..T-1).
  2. Field recall: `field_j(q) = sum_t W[t, q, j] * x_t[j]` for raw binary events `x_t` (no exact-codeword lookup; zero/blank slots contribute nothing).
  3. Scores: `score[c] = sum_j field_j(q) * C[c, j] = (field @ C.T)[c]`.
  4. Winner-take-all cleanup: `pred = argmax_c score[c]`; emit hard spike logits `16 * C[pred] - 8`.
- **Equivalence check:** on exact codewords `x_t = C[s_t]`, `field_j * C[c,j]` summed over `j` equals `K[t,q,s_t,c]` from Stage 1; a unit test checks field scores against the K-tensor cleanup on exact codewords. RHEM-F is a fixed mechanism with **zero fitted weights** and reads **no training split** (`training_examples = 0`, `training_data_bytes = 0`, `logical_forward_macs = 0`, `logical_update_writes = 0`); fit synthesis cost is `B * T^2 * D` cosine evaluations.
- **Dev-only pilot (seeds 30–32, before registration):** RHEM-F mean dev F1 was 1.000 / 1.000 / 1.000 on S0 / S1 / S2 clean, 0.9983 on flip p=0.03, 0.9962 on flip p=0.05, 0.8883 on erase p=0.50, 0.6504 on erase p=0.75, and 0.9994 on the T=8 irregular-slot task. These values selected the task/noise levels below; no held-out seed was inspected.

## Task family — PREC-2

`make_prec2_task(seed, C, D, S, T, n_events, noise, n_train=2000, n_test=400)` (in `src/freefall_origin/rhem2.py`):

- `C` symbols are unique sparse binary codewords, each `S` ones of `D` bits, from `np.random.default_rng(9_170_000 + seed)`.
- Each trial has `T` slots; `n_events` distinct slots (sorted; default `n_events = T`) are occupied by codewords indexed by random symbols; the remaining slots are blank zero vectors. A queried occupied slot is chosen uniformly over the `n_events` events (balanced across trials); `query` is the `T`-dim one-hot of that actual slot; target `Y` is the clean `S`-of-`D` codeword at that slot.
- Train trials use `np.random.default_rng(9_172_000 + seed)`; test trials use `np.random.default_rng(9_173_000 + seed)`.
- Optional event corruption (same distribution applied independently to train and test events; targets/query stay clean): `flip` flips each bit independently with probability `p`; `erase` zeroes each active (1) bit independently with probability `p`; `none` leaves events clean. Noise RNG seeds: train `9_174_000 + seed`, test `9_175_000 + seed`.
- At the Stage 1 shape (`C=12, D=64, S=4, T=4, n_events=4`, no noise) PREC-2 is a re-seeded PREC-1-style task (different seed bases, so not a reuse of Stage 1 seeds).

### Pre-registered conditions (8)

| ID | Group | C | D | S | T | n_events | Noise |
|---|---|---|---|---|---|---|---|
| `clean_S0` | scaling | 12 | 64 | 4 | 4 | 4 | none |
| `clean_S1` | scaling | 24 | 128 | 8 | 4 | 4 | none |
| `clean_S2` | scaling | 32 | 128 | 8 | 6 | 6 | none |
| `noise_flip03_S0` | noise | 12 | 64 | 4 | 4 | 4 | flip p=0.03 |
| `noise_flip05_S0` | noise | 12 | 64 | 4 | 4 | 4 | flip p=0.05 |
| `noise_erase50_S0` | noise | 12 | 64 | 4 | 4 | 4 | erase p=0.50 |
| `noise_erase75_S0` | noise | 12 | 64 | 4 | 4 | 4 | erase p=0.75 |
| `varied_t8_S0` | varied | 12 | 64 | 4 | 8 | 4 | none |

`varied_t8_S0` changes the temporal layout to 8 slots with 4 occupied events and blank gaps (query space and model `W` are over 8 slots), testing irregular timing/blank-slot handling beyond contiguous PREC-1.

### Baselines and dev tuning (seeds 30–32)

Two strong tuned dense codebook-aware baselines are used in every condition; both receive the fixed task codebook and compute the `events @ C.T` codebook projection **inside** the timed training/inference call (same information access as RHEM-F; raw MLP and GRU are omitted because H08 already showed codebook-aware MLP-64 was the strongest fair baseline and GRU was far below parity):

- **`dense_linear_cb`:** input = flattened `events @ C.T` (`T*C`) + query (`T`) -> `Linear(T*C+T, D)` logits.
- **`dense_mlp64_cb`:** same input -> `Linear(T*C+T, 64)` -> ReLU -> `Linear(64, D)` logits.

Grid for both: `lr in {0.003, 0.01}` × `epochs in {8, 16}`, batch 64, Adam + BCEWithLogitsLoss, 2 torch threads. For each condition independently, select the config with highest mean dev top-`S` F1 over seeds 30–32, tie-break lower dev BCE; refit the selected config per held-out seed (seed fixes torch init and shuffling). RHEM-F has no trainable configuration (`B=4` fixed).

### Metrics, comparator, and decision rule

- **Primary capability per condition:** top-`S` micro-F1 on the clean sparse targets (the existing `binary_metrics` top-k uses the target's `S` ones), mean ± sd over held-out seeds 721–725. Report exact pattern accuracy and BCE from emitted logits as secondary metrics.
- **Capability parity:** RHEM-F mean F1 ≥ best held-out dense baseline mean F1 − 0.01 absolute **in every one of the 8 conditions**. If any condition fails, verdict is `killed_stage2_capability_parity_failed` (failed conditions listed); no Stage 3 resource justification follows.
- **Primary comparator per condition:** the baseline with the best held-out mean F1; if baselines are within 0.01 F1, use the tied baseline with lower mean `model_bytes`.
- **Resources:** full `resources.py` vector in isolated child processes per model × condition × held-out seed: 3 timed trials after unmeasured warm-up (median + raw repeats), 5 ms RSS sampling, training wall/CPU, training peak RSS, RSS delta, process working set, inference wall/CPU per sample, logical counters, parameters, model bytes, training examples/data bytes, energy `null` (not instrumented; blocks a full gate pass). Inference timing includes all preprocessing from raw events/query. Dense baseline `parameters` = trainable parameters (fixed codebook not counted, same as H08); `training_data_bytes` includes task events, query, codebook, targets. RHEM-F parameters/model bytes count stored `C + W`.
- **Resource reporting:** for each condition compute paired RHEM-F / primary-comparator ratios and the full 80% gate report (`evaluate_resource_gate`, target ratio 0.20), plus the Stage 1-style check (parity AND at least one measured physical axis ≥1.5× lower AND no axis worse: >10% timing, >0% other). Overall strict gate status: `fail` if any condition's gate fails; `incomplete` if none fails but energy is missing; `pass` only if all pass. Energy is missing, so overall `pass` is not expected.
- **Overall Stage 2 verdict:** if all 8 conditions pass capability parity -> `survives_stage2_screen_energy_unmeasured`; otherwise `killed_stage2_capability_parity_failed`. Survival is a capability-screen outcome only and must be reported alongside strict gate failures, unmeasured energy, and the narrow synthetic mechanism scope. Stage 3 language/compiler/hardware work is not justified by Stage 2 survival alone; it requires broad matched-capability resource results.

### Reporting

Write `results/h08_stage2_results.json` (config, dev selection grid, records, per-condition summaries, ratios, per-condition verdicts, overall verdict) and update `docs/STAGE2_RESULTS.md`, `docs/RESULTS.md`, `docs/LIMITATIONS.md`, `docs/ROADMAP.md`, `docs/CYCLE3_PLAN.md`, vault notes, and the org profile. Keep all Stage 1 files and results intact. No new release tag is implied by a Stage 2 screen.
