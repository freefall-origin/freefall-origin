---
type: paper-outline
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, publication]
---

# Research Note Outline (preliminary; not a submitted paper)

**Working title:** *Precision-Gated Predictive Associative Computation: A Controlled Study of Error-Gated Sparse Learning*

**Claim class:** research note / preliminary empirical report, not a breakthrough paper. Write only after independent replication and a natural-data test (see [[ROADMAP]]).

1. **Abstract:** one residual gate in a local predictive matrix reduces writes ~2.0–6.7× relative to ungated local learning across loads and shifts, lowers error overshoot, and speeds recovery after abrupt rule switches on synthetic sparse-event streams, with a measurable calibration cost. Tuned one-pass dense Adam matches or slightly beats it and is ~12–16× faster in wall time; the linear model fails non-additive XOR. No efficiency advantage over dense baselines, natural-task, or energy claim.
2. **Introduction:** cost of dense training/plasticity; local/event-driven alternatives; limited question.
3. **Related work:** predictive coding and associative memory [15–20]; STDP/three-factor rules [24–26]; recall-gated plasticity [27]; SNN/HDC event systems [28–36]; event-gated computation. State honestly that pieces are known.
4. **Model:** PG-PAN equations, gate, complexity, Bayes oracle, dead-zone analysis.
5. **Methods:** generator and drift generator, seeds 101–105 / 201–205 / 301–305, baselines, metrics, pre-registered tolerances.
6. **Results:** E1 table + paired tests; E2 switch; E3 corruption curve; E4 fairness (tuned one-pass baselines, matched budgets, wall time; negative); E5 stress tests (capacity/load, five switches, gradual drift, XOR negative control); E6 natural eventized handwritten digits (tuned dense linear/MLP match or beat local; MLP significantly better on F1/PA/BCE); negative results (no sample-efficiency, accuracy, or wall-time win over tuned dense baselines, BCE cost, shrinking gate write cut under load, comparator-dependent write accounting).
7. **Limitations:** synthetic/additive task, proxy eventization of static digits, single layer, dense output/storage, no energy/hardware, n=5 seeds, prior-art overlap, comparator-dependent write accounting, hyperparameters reused across E5 load sweep, E6 protocol amendments documented.
8. **Future work / pivot:** pivot to H05/H07; if PG-PAN is revisited, add sparse Hopfield/HDC baselines, two-layer local stack, uncertainty-aware gates, and true event-camera/temporal data.
9. **Artifact/reproducibility:** repo tag, CPU runtime, tests, raw JSON.
