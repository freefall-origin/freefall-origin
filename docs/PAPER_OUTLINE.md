---
type: paper-outline
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, publication]
---

# Research Note Outline (preliminary; not a submitted paper)

**Working title:** *Precision-Gated Predictive Associative Computation: A Controlled Study of Error-Gated Sparse Learning*

**Claim class:** research note / preliminary empirical report, not a breakthrough paper. Write only after independent replication and a natural-data test (see [[ROADMAP]]).

1. **Abstract:** one residual gate in a local predictive matrix reduces writes ~3.3–4.6× relative to ungated local learning and speeds recovery after a rule switch on a synthetic sparse-event task, with a measurable calibration cost. A tuned one-pass dense Adam baseline matches or slightly beats it and is ~12–16× faster in wall time; no efficiency advantage over dense baselines, natural-task, or energy claim.
2. **Introduction:** cost of dense training/plasticity; local/event-driven alternatives; limited question.
3. **Related work:** predictive coding and associative memory [15–20]; STDP/three-factor rules [24–26]; recall-gated plasticity [27]; SNN/HDC event systems [28–36]; event-gated computation. State honestly that pieces are known.
4. **Model:** PG-PAN equations, gate, complexity, Bayes oracle, dead-zone analysis.
5. **Methods:** generator, seeds 101–105 / 201–205, baselines, metrics, pre-registered tolerances.
6. **Results:** E1 table + paired tests; E2 switch; E3 corruption curve; E4 fairness (tuned one-pass baselines, matched budgets, wall time; negative); negative results (no sample-efficiency or wall-time win, BCE cost, tuning sensitivity).
7. **Limitations:** synthetic/additive task, single layer, dense output/storage, no energy/hardware, n=5 seeds, prior-art overlap, comparator-dependent write accounting.
8. **Future work:** E5 stress tests (capacity/overlap, multiple/gradual switches, non-additive negative controls), E6 natural sparse events, sparse Hopfield/HDC baselines, two-layer local stack.
9. **Artifact/reproducibility:** repo tag, CPU runtime, tests, raw JSON.
