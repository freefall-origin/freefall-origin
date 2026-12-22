---
type: assessment
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, assessment]
---

# Scientific Assessment — after Cycle 1 (E4 fairness test)

**Links:** [[README]] · [[RESULTS]] · [[FAILURES]] · [[ROADMAP]]

## Verdict after E4

E4 removes the efficiency interpretation of Cycle 0. On the same synthetic sparse-event task, development-tuned one-pass dense Adam baselines match or slightly beat PG-PAN on accuracy, are clearly better calibrated, and run about 12–16× faster in measured CPU wall time. PG-PAN's only surviving measured effects are mechanism-level: one-pass local learning reaches roughly the same accuracy plateau without backprop, residual gating reduces writes relative to the *ungated local learner* (3.3–4.6×) at a small accuracy benefit and a calibration cost, and the gate transiently opens and speeds recovery after a rule switch.

The project still has **not** produced a general AI architecture, a natural-task advantage, a deep local-learning system, or an energy/hardware measurement. The classification is now: **new combination of known principles, with a reproducible mechanism observation on a synthetic task — not a demonstrated efficiency advantage over tuned dense baselines.**

## Evidence after E4 (n=5 held-out seeds 101–105)

- Tuned one-pass dense linear: F1 0.8604 ± 0.0053, exact pattern accuracy 0.8341 ± 0.0045, BCE 0.0809, wall 0.13 s.
- Tuned one-pass dense MLP-64: F1 0.8612 ± 0.0059, exact pattern accuracy 0.8401 ± 0.0041, BCE 0.0783, wall 0.17 s.
- Selected gated PG-PAN (θ=0.05, η=0.01): F1 0.8610 ± 0.0053, exact pattern accuracy 0.8364 ± 0.0035, BCE 0.0908, edge writes 9.40M, wall 2.15 s.
- Primary gated PG-PAN (θ=0.05, η=0.05): F1 0.8595 ± 0.0048, exact pattern accuracy 0.8284 ± 0.0061, BCE 0.0897, edge writes 6.64M, wall 1.97 s.
- Paired selected-local minus dense one-pass: vs linear F1 +0.00064 (p=0.057), pattern accuracy −0.00232 (p=0.062), BCE +0.0099 (p<1e-5); vs MLP-64 F1 −0.00014 (p=0.614), pattern accuracy −0.00372 (p=0.060), BCE +0.0125 (p<1e-5).
- At matched ~1.9 s wall time, dense linear/MLP have completed 13.6/10.0 epochs and reach F1 0.8605/0.8612, statistically above the primary local learner (paired p=0.019 / 0.0094).
- Matched counted training-MAC budget (~30.7M) allows dense baselines only ~625 examples: F1 0.49 (linear) and 0.10 (MLP), at 0.04–0.05 s wall time. MAC counters are not a useful practical compute proxy here.
- Gating still reduces local edge writes vs ungated local: 3.27× at selected θ=0.05, η=0.01 and 4.62× at primary θ=0.05, η=0.05. However, dense minibatch Adam (batch 256, 98 steps) performs ~1.62M parameter writes per pass (~4.85M with moment buffers), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. The write comparison is comparator-dependent.
- E2 and E3 remain as reported: gated recovery to 90% of pre-switch F1 in 1,000 vs 1,500 steps (writes 4.31×/5.05× lower pre/post), and graceful but far-from-Bayes degradation under high cue corruption.

## Earlier evidence that still stands

- The gate opens transiently after an unannounced rule switch and recovers in 1,000 steps vs 1,500 ungated in all five E2 seeds, with ~5× fewer writes post-switch.
- Code, seeds, raw JSON, Bayes oracle, negative results, and limitations are public and reproducible (4/4 smoke tests; all experiments CPU-only).
- Prior-art classification is unchanged: predictive-coding associative memories, sparse Hebbian continual learning, recall-gated plasticity, and event-sparse HDC already exist; no priority claim is made.

## Evidence against overclaiming

- No sample-efficiency advantage over tuned one-pass dense baselines; no wall-clock advantage (dense is much faster at this scale); no established write advantage over minibatch Adam; no energy or hardware measurement.
- Calibration is worse than both dense baselines and worse than the ungated local learner.
- Dense output evaluation and dense `W` storage remain; natural data, deep stacks, compositional generalization, non-additive targets, and long temporal dependencies are untested.
- E3 still shows a large gap to the exact Bayes reference under heavy noise.

## Decision

**Continue only as a bounded falsification cycle, not as a scaling bet.** Run the remaining pre-registered stress tests (E5: capacity/overlap, multiple or gradual switches, adversarial/XOR-like negative controls) and one natural eventized task (E6) to determine whether the local-gate mechanism shows any robust advantage outside this synthetic additive setting. Do not present PG-PAN as an efficient alternative to backpropagation on current evidence. If E5/E6 show no advantage that survives fair baselines, publish the negative report and pivot to H05/H07. See [[ROADMAP]] gates G1–G3.

## History: Cycle 0 assessment (superseded on efficiency claims)

The original Cycle 0 note said: "The project produced a reproducible, honestly bounded mechanism-level result and a public-ready research package... a new combination of known principles, with a small measured efficiency/adaptation effect on a synthetic task," and cited being "within 0.0015 F1 of a parameter-matched MLP-64 and far cheaper in algorithmic forward MACs (13.3×) and writes (4.6× vs ungated; 61.7× vs dense)." Those numerical comparisons remain reproducible against their original 20-epoch baselines, but E4 shows they do not survive tuned one-pass dense baselines; the Cycle 0 efficiency interpretation is withdrawn. The original decision was "Continue for one more cycle, conditionally" pending compute-matched baselines and a natural task.
