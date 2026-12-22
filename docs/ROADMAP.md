# 90-day roadmap (starting from v0.1)

The dates are relative (Day 0 = 2026-12-22) and are a plan, not completed work. A failed experiment is a valid reason to change direction.

## Current cycle (post-v0.4.0) — Cycle 3: 80% less of everything at matched capability

Opened 2026-12-22 after the negative E4–E6 bounded falsification cycle. Target: matched or greater capability at ≤20% of a tuned baseline on every measured resource axis, via a different architecture and (if justified by profiling) a new language/compiler/hardware mapping. See `docs/CYCLE3_PLAN.md`.

- **Stage 0 (done):** pre-registered gate + resource harness (`src/freefall_origin/resources.py`), R0 baseline calibration (`experiments/run_resource_profile.py`, `results/r0_resource_profile.json`). R0 is not candidate evidence.
- **Stage 1 (run 2026-12-22; both killed):** pre-registered H05/H07 screens in `docs/STAGE1_PROTOCOL.md`; results in `docs/STAGE1_RESULTS.md`. RVSEE solved the toy retrieval but failed the inference-timing rule; PREC failed capability parity. No Stage 2 until a revised pre-registered screen survives.
- **Stage 2+:** scaling check at ≥3 sizes; language/compiler/hardware co-design only if a surviving mechanism or profiling justifies it; no frontier/strong-AI claim before broad capability parity, real hardware/energy/cost measurement, and independent replication.

## Days 1–15 — Replicate and falsify v0.1

- Re-run E1–E6 on a second machine and check seed stability.
- Add stronger alternative baselines: Hopfield/modern Hopfield associative memory, hyperdimensional computing prototypes, sparse logistic regression, and a small spiking/reservoir predictor if feasible. (E4 learning curves and matched-budget comparisons are done and negative for PG-PAN's efficiency claims; see `docs/RESULTS.md`.)
- Write a public replication note including negative results.
- Open GitHub repository with v0.1 code, docs, issue templates, and a tagged release.

## Days 16–30 — Stress the gate

- **Done (E5, v0.4):** tested five abrupt switches, gradual drift, capacity/load sweep, and XOR control. Gate survives relative to ungated local learning but fails XOR and shows no advantage over tuned dense baselines. See `docs/RESULTS.md`.
- Compare gate statistics: absolute residual, standardized residual, loss, margin, posterior variance (not yet done).
- Quantify calibration (`ECE`, Brier, BCE) and attempt a bias-corrected gate.
- Sweep codeword overlap, active-bit density, and higher-order transition rules; document where the single layer breaks.

## Days 31–50 — Deepen the mechanism

- Prototype a two-layer local predictive stack with per-layer residuals and sparse events (no backprop). Determine whether layer-wise local training works at all.
- Add eligibility traces for delayed targets and compare with a GRU/MLP window baseline.
- Characterize memory capacity and interference of `W` under overlapping patterns.
- Formalize the thresholded stochastic update and state convergence conditions or counterexamples.

## Days 51–70 — Natural data and hardware-aware evaluation

- **Done (E6, v0.4, negative):** eventized handwritten digits (`sklearn.load_digits`) vs tuned dense baselines; dense linear/MLP match or beat local on F1, pattern accuracy, and BCE with no decisive wall-time disadvantage. See `docs/RESULTS.md`.
- Measure CPU/GPU wall time, energy where available, instruction counts, and memory footprint (not done; E6 wall time only).
- Quantize weights and simulate event-driven hardware cost; decide whether hardware co-design is worth pursuing.

## Days 71–90 — Decide and communicate

- **Decision after E6 (2026-12-22): no PG-PAN scaling.** E4–E6 did not establish a robust advantage over tuned dense baselines. Publish the negative/mechanism report (v0.4) and pivot to the next hypotheses (H05 relational/vector-symbolic event engine, H07 predictive reservoir event computer) rather than investing in T4/frontier-model scaling of PG-PAN. Cycle 3 opened under the 80% resource target (see top section and `docs/CYCLE3_PLAN.md`).
- If no: publish a negative report and pivot to the next hypothesis from the backlog (for example, relational VSA or morphogenetic associative automata).
- If yes: write a workshop preprint with a reproducibility package and launch a call for falsification/replications.
- Update roadmap, contribution guide, and research log with the evidence.
