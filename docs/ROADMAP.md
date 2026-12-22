# 90-day roadmap (starting from v0.1)

The dates are relative (Day 0 = 2026-12-22) and are a plan, not completed work. A failed experiment is a valid reason to change direction.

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

- **Decision after E6 (2026-12-22): no PG-PAN scaling.** E4–E6 did not establish a robust advantage over tuned dense baselines. Publish the negative/mechanism report (v0.4) and pivot to the next hypotheses (H05 relational/VSA, H07 morphogenetic/developmental associative automata) rather than investing in T4/frontier-model scaling of PG-PAN.
- If no: publish a negative report and pivot to the next hypothesis from the backlog (for example, relational VSA or morphogenetic associative automata).
- If yes: write a workshop preprint with a reproducibility package and launch a call for falsification/replications.
- Update roadmap, contribution guide, and research log with the evidence.
