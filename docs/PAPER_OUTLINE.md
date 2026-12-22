---
type: paper-outline
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, publication]
---

# Research Note Outline (preliminary; not a submitted paper)

**Working title:** *Precision-Gated Predictive Associative Computation: A Controlled Study of Error-Gated Sparse Learning*

**Claim class:** research note / preliminary empirical report, not a breakthrough paper. Write only after independent replication and a natural-data test (see [[ROADMAP]]).

1. **Abstract:** one residual gate in a local predictive matrix reduces writes ~4.6× and recovers faster after a rule switch on a synthetic sparse-event task, with a small accuracy/calibration cost; no natural-task or energy claim.
2. **Introduction:** cost of dense training/plasticity; local/event-driven alternatives; limited question.
3. **Related work:** predictive coding and associative memory [15–20]; STDP/three-factor rules [24–26]; recall-gated plasticity [27]; SNN/HDC event systems [28–36]; event-gated computation. State honestly that pieces are known.
4. **Model:** PG-PAN equations, gate, complexity, Bayes oracle, dead-zone analysis.
5. **Methods:** generator, seeds 101–105 / 201–205, baselines, metrics, pre-registered tolerances.
6. **Results:** E1 table + paired tests; E2 switch; E3 corruption curve; negative results (exact pattern gap 0.0103, BCE cost, wall time 1.2–1.5×).
7. **Limitations:** synthetic/additive task, single layer, dense output/storage, no energy/hardware, n=5 seeds, prior-art overlap.
8. **Future work:** compute-matched baselines, sparse Hopfield/HDC baselines, two-layer local stack, natural sparse events.
9. **Artifact/reproducibility:** repo tag, CPU runtime, tests, raw JSON.
