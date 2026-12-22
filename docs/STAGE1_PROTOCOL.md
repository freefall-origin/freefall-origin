# Cycle 3 Stage 1 — Pre-registered H05/H07 screening protocol

**Registered:** 2026-12-22, before any candidate model run or held-out evaluation. This protocol is fixed for Stage 1; any later change must be recorded as an amendment with the original protocol preserved.

This is a **screening** stage under the Cycle 3 gate (`docs/CYCLE3_PLAN.md`). It asks whether either candidate mechanism shows (a) capability parity with tuned dense baselines on a pre-declared task and (b) a credible measured resource signal worth scaling. A Stage 1 survivor is **not** evidence of frontier/strong-AI capability or of the 80% target.

No new programming language or compiler is built in Stage 1. The language/compiler workstream is Stage 3 and starts only if a candidate survives and profiling justifies it. Stage 1 candidates and baselines are Python prototypes; any language claim must wait for measured gains.

## Common rules

- **Split discipline:** development seeds 0–2 for hyperparameter selection; held-out seeds 701–705 for report-only evaluation. The codebook/scene/data seeds are separate from held-out seeds and fixed by formula in the scripts.
- **Fair baselines:** dense baselines are tuned on dev seeds (same grids for candidate and baselines) before held-out runs. No untuned baselines; no selecting on held-out seeds.
- **Primary capability:** pre-declared primary metric per screen (exact retrieval accuracy for H05; top-4 micro-F1 for H07), mean ± sd across 5 seeds. Candidate must satisfy parity: candidate mean ≥ best tuned baseline mean − 0.01 (1 point absolute on the primary metric). Secondary metrics are reported but do not replace capability parity.
- **Resources:** full `resources.py` vector per model × held-out seed in isolated child processes: training wall/CPU time, 5 ms sampled peak RSS, training RSS delta, OS process high-water mark, inference wall/CPU per sample, logits/model bytes, energy (unmeasured → `null` with reason), logical forward MACs, logical update writes, parameters, model bytes, training examples, training data bytes. Repeated timing trials (3 trials, unmeasured warm-up, median + raw spreads) as in R0.
- **Energy:** not instrumented on this CPU-only laptop; energy axes remain `null`. Therefore no candidate can receive a full gate `pass`; gate status is at best `incomplete`.
- **Stage 1 survivor rule (pre-declared):** capability parity passes AND at least one measured physical axis (training wall, training CPU, training peak RSS, inference wall or inference CPU per sample) shows ≥1.5× lower value than the primary tuned comparator AND no measured axis is worse than the comparator by >10% for timing axes or >0% (i.e., must be ≤ baseline) for memory/model-size/logical axes. Any capability failure kills the candidate regardless of resources. A candidate surviving only on a toy proxy with no plausible scaling path is explicitly marked **narrow toy signal, not scaled** rather than upgraded to a general claim.
- **Comparator:** candidate is reported against the tuned baseline with the best held-out capability (if tied within 0.01, the baseline with lower resource footprint is used as primary comparator for honesty), and against all baselines in the full JSON.

## H05 — RVSEE screen (RVSEE-1): compositional role–filler retrieval

**Mechanism tested:** sparse binary vector-symbolic binding/bundling/unbinding with nearest-codebook cleanup, versus dense classifiers on the same bundle/query inputs.

**Task:** `D = 512`-bit binary hypervectors; `R = 6` roles, `F = 12` fillers, generated independently per seed with Bernoulli(0.5) bits from a fixed seed formula. For each seed, each role's 12 filler combinations are split into 8 train and 4 held-out role–filler pairs (disjoint per role; every role and filler appears in both splits across roles).

- A scene has `K = 3` distinct roles, each bound to a filler from that role's split set. Bundle = bitwise majority of the three XOR-bound role⊕filler vectors.
- A query gives the bundle and one queried role; target is the filler index attached to that role in the scene.
- Train scenes: 3,000 per seed, all pairs from the train split. Test scenes: 600 per seed, all pairs from the held-out split. Inputs and queries are fixed per seed and shared across models.
- Dense baselines receive the bundle as ±1 float vector (512 dims) concatenated with a 6-dim role one-hot, and predict the 12-way filler class.

**Candidate RVSEE:** role/filler codebooks stored bit-packed (`uint64`/packed bytes); unbind = bundle XOR queried role code; cleanup = minimum Hamming distance over the 12 filler codes; predicted filler = argmax. Codebook only; no fitting on train scenes.

**Baselines and dev tuning (seeds 0–2):** dense linear classifier and dense MLP-64 ReLU with Adam cross-entropy, grid: hidden ∈ {None, 64}, lr ∈ {0.003, 0.01, 0.03}, epochs ∈ {8, 16}, batch 64. Select by best dev accuracy, tie-break lower dev BCE. Refit selected config per held-out seed on that seed's train scenes.

**Held-out evaluation (seeds 701–705):** test accuracy on 600 held-out-pair scenes per seed. Logical counters: candidate counts bit operations for unbinding/cleanup conservatively as D + F·D per query; training MACs = 0, update writes = 0; model bytes = packed codebook bytes. Dense baselines count forward MACs and optimizer-step parameter writes as in R0. Inference includes any unpacking per call.

## H07 — PREC screen (PREC-1): delayed sparse event recall

**Mechanism tested:** fixed sparse recurrent reservoir over sparse event sequences plus an error-gated local readout, versus dense sequence models trained with backpropagation.

**Task:** `C = 12` symbols represented as 4-of-64 sparse binary event codewords (fixed codebook per seed, seed formula in code). Each trial presents `L = 4` random symbol steps (one event codeword per step), then `delay = 8` blank event steps, then a 4-dim query one-hot indicating which of the 4 positions to recall. Target = the 4-of-64 codeword of the item at the queried position. Train: 2,000 trials per seed; test: 400 trials per seed; positions balanced uniformly.

**Candidate PREC:**
- Fixed sparse reservoir `N = 128` units: `W_in` (64×128, 10% nonzero uniform[-1,1]); recurrent `U` (128×128, 10% nonzero, scaled so spectral radius ≤ 0.9), stored as sparse CSR arrays (actual stored bytes counted).
- State: `r_t = (1-α) r_{t-1} + α tanh(x_t W_in + r_{t-1} U)`, starting at zero; run 4 event steps then 8 blank steps. Readout features = `[r_12, query_one-hot]` (132 dims) plus bias.
- Local readout learning: one pass over shuffled training trials: `z = W_out φ; p = sigmoid(z); e = y - p; update row j iff |e_j| > θ: W_out[j] += η e_j φ; b_j += η e_j`. No BPTT; reservoir fixed.
- Dev tuning (seeds 0–2): reservoir `α ∈ {0.3, 0.6}`, `ρ = 0.9`, readout `η ∈ {0.03, 0.08}`, `θ ∈ {0.02, 0.05}`. Select by dev top-4 F1 (tie-break dev BCE). Reservoir generation seed fixed per data seed; readout uses one training pass.

**Baselines and dev tuning (seeds 0–2):**
- Dense MLP-64 on flattened inputs `[4 event steps × 64 dims, query one-hot 4 dims]` → 64 logits, Adam BCE. Grid: lr ∈ {0.003, 0.01}, epochs ∈ {8, 16}, batch 64.
- Dense GRU-64 (input 64, hidden 64) over the 12 event/blank steps; last hidden state concatenated with 4-dim query → linear 68→64 logits, Adam BCE. Grid: hidden ∈ {32, 64}, lr ∈ {0.003, 0.01}, epochs ∈ {8, 16}, batch 64.
- Select each baseline family by best dev top-4 F1 (tie-break dev BCE); refit selected config per held-out seed.

**Held-out evaluation (seeds 701–705):** primary metric top-4 micro-F1 on 64-bit sparse targets (matching E1–E6 metrics); report exact pattern accuracy and BCE. Candidate logical counters: reservoir event/recurrent MACs + readout forward/update MACs/writes; baselines count forward MACs and optimizer-step parameter writes as in R0 (notes document that backward work is not included in the forward-only comparator count).

## Kill and report rules

- Kill a candidate at Stage 1 if capability parity fails, or if it shows no ≥1.5× physical resource reduction with other measured axes within parity, or if results are only a toy proxy with no credible scaling path.
- Report every run (including failures/negative results), raw timing repeats, energy `null` reasons, gate status (`incomplete` if capability passes and no axis fails but energy is missing), and exact environment metadata. No frontier/AGI claim is permitted from Stage 1.
- A surviving candidate proceeds to Stage 2 scaling tests (≥3 sizes/scales, multiple seeds) before any Stage 3 language/compiler/hardware co-design.
