# 90-day roadmap (starting from v0.1)

The dates are relative (Day 0 = 2026-12-22) and are a plan, not completed work. A failed experiment is a valid reason to change direction.

## Days 1–15 — Replicate and falsify v0.1

- Re-run E1–E4 on a second machine and check seed stability.
- Add stronger alternative baselines: Hopfield/modern Hopfield associative memory, hyperdimensional computing prototypes, sparse logistic regression, and a small spiking/reservoir predictor if feasible. (E4 learning curves and matched-budget comparisons are done and negative for PG-PAN's efficiency claims; see `docs/RESULTS.md`.)
- Write a public replication note including negative results.
- Open GitHub repository with v0.1 code, docs, issue templates, and a tagged release.

## Days 16–30 — Stress the gate

- Test the gate on nonstationary noise, multiple switches, gradual drift, and adversarial noise.
- Compare gate statistics: absolute residual, standardized residual, loss, margin, posterior variance.
- Quantify calibration (`ECE`, Brier, BCE) and attempt a bias-corrected gate.
- Sweep codeword overlap, active-bit density, and higher-order transition rules; document where the single layer breaks.

## Days 31–50 — Deepen the mechanism

- Prototype a two-layer local predictive stack with per-layer residuals and sparse events (no backprop). Determine whether layer-wise local training works at all.
- Add eligibility traces for delayed targets and compare with a GRU/MLP window baseline.
- Characterize memory capacity and interference of `W` under overlapping patterns.
- Formalize the thresholded stochastic update and state convergence conditions or counterexamples.

## Days 51–70 — Natural data and hardware-aware evaluation

- Test a sparse eventized version of a standard small task (for example, event-camera digits or binarized MNIST) against parameter- and compute-matched baselines.
- Measure CPU/GPU wall time, energy where available, instruction counts, and memory footprint.
- Quantize weights and simulate event-driven hardware cost; decide whether hardware co-design is worth pursuing.

## Days 71–90 — Decide and communicate

- Go/no-go review: does PG-PAN show a meaningful advantage over strong alternatives on any task beyond toy synthetic streams?
- If no: publish a negative report and pivot to the next hypothesis from the backlog (for example, relational VSA or morphogenetic associative automata).
- If yes: write a workshop preprint with a reproducibility package and launch a call for falsification/replications.
- Update roadmap, contribution guide, and research log with the evidence.
