---
type: assessment
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, assessment]
---

# Final Scientific Assessment — Cycle 0

**Links:** [[README]] · [[RESULTS]] · [[FAILURES]] · [[ROADMAP]]

## Verdict

The project produced a reproducible, honestly bounded mechanism-level result and a public-ready research package. It did **not** produce a new general AI architecture, a natural-task advantage, a deep local-learning system, or an energy measurement. The correct classification is: **new combination of known principles, with a small measured efficiency/adaptation effect on a synthetic task.**

## Evidence for continuing

- One-pass local learner is within 0.0015 F1 of a parameter-matched MLP-64 and far cheaper in algorithmic forward MACs (13.3×) and writes (4.6× vs ungated; 61.7× vs dense).
- The gate opens under an unannounced rule switch and recovers in 1,000 steps vs 1,500 ungated in all five seeds, with ~5× fewer writes.
- The code, seeds, raw results, Bayes oracle, negative results, and limitations are public-ready and reproducible (4/4 smoke tests; experiments run on CPU).
- The idea has a clear falsification path and a 90-day go/no-go plan.

## Evidence against overclaiming

- Exact pattern accuracy is 1.03 points below the MLP (paired p=0.017); F1 is also statistically lower; BCE is worse (0.0897 vs 0.0767).
- CPU wall-time gain is only 1.2–1.5×; no energy/hardware result; dense output evaluation and dense `W` remain.
- E3 shows a large gap to the Bayes oracle under heavy noise; natural data and compositional generalization are untested.
- Prior art already contains predictive-coding associative memories, sparse Hebbian continual learning, recall-gated plasticity, and event-sparse HDC; no priority claim is made.

## Decision

**Continue for one more cycle, conditionally.** Spend the next cycle on a compute-matched baseline and one natural sparse-event task. Stop or pivot if the gate's write advantage disappears under fair compute accounting or if exact accuracy falls >0.02 below a tuned baseline. Do not present PG-PAN as a validated architecture until those tests are independently reproduced. See [[ROADMAP]] gates G1–G3.
