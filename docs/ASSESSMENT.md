---
type: assessment
project: FreeFall Origin
updated: 2026-12-22
tags: [freefall-origin, assessment]
---

# Scientific Assessment — after E6 (bounded falsification cycle complete)

**Links:** [[README]] · [[RESULTS]] · [[FAILURES]] · [[ROADMAP]]

## Verdict after E6

E4 removes the efficiency interpretation of Cycle 0. On the synthetic sparse-event task, development-tuned one-pass dense Adam baselines match or slightly beat PG-PAN on accuracy, are clearly better calibrated, and run about 12–16× faster in measured CPU wall time. E5 stress-tests the surviving mechanism observation on held-out seeds 301–305: the gate's write-saving, lower-overshoot, and faster-recovery effects survive repeated abrupt switches and gradual drift **relative to ungated local learning**, but not relative to tuned dense baselines, shrink under active-bit load, and fail a non-additive XOR control (local and dense linear stay at 50% bit accuracy; MLP-64 reaches 100%).

E6 closes the bounded natural-data test on eventized handwritten digits (held-out seeds 601–605). Tuned one-pass dense linear (F1 0.8571, PA 0.6018, BCE 0.0575) and MLP-64 (F1 0.8811, PA 0.7427, BCE 0.0432) match or beat PG-PAN local (F1 0.8519, PA 0.5756, BCE 0.0793); MLP differences are statistically significant (F1 p=0.010, PA p=0.00013, BCE p=3e-5). Local training takes 0.145 s vs 0.147 s (dense linear) and 0.206 s (dense MLP). Wall-matched dense linear (1,315 examples) matches/beats local on all three metrics; wall-matched dense MLP (945 examples) has similar F1 but better PA/BCE. Compute-matched dense underfits, reflecting the same sparse-counter limitation seen in E4.

The project has **not** produced a general AI architecture, a natural-task advantage, a deep local-learning system, or an energy/hardware measurement. The final classification is: **new combination of known principles, with a reproducible mechanism observation on synthetic additive streams — falsified as an accuracy or efficiency advantage over tuned dense baselines, including on one bounded natural eventized task.** Per the pre-committed gate, the program pivots to H05/H07 rather than scaling PG-PAN.

## Evidence after E6 (n=5 held-out seeds 601–605)

- **Task:** sklearn bundled UCI handwritten digits (8×8), each image eventized to 16-of-128 binary pixels; fixed random 8-of-128 sparse digit-class codes; stratified 75/25 split per seed. Dev seeds 0–2 selected local `η=0.05, θ=0.05` and dense `batch=8, lr=0.03`.
- **Tuned one-pass:** local F1 0.8519 ± 0.0090, PA 0.5756 ± 0.0089, BCE 0.0793 ± 0.0018; dense linear F1 0.8571 ± 0.0097, PA 0.6018 ± 0.0258, BCE 0.0575 ± 0.0021; dense MLP-64 F1 0.8811 ± 0.0215, PA 0.7427 ± 0.0325, BCE 0.0432 ± 0.0051.
- **Paired local-minus-dense:** linear F1 −0.0052 (p=0.30), PA −0.0262 (p=0.098), BCE +0.0218 (p<1e-5); MLP F1 −0.0291 (p=0.010), PA −0.1671 (p=0.00013), BCE +0.0361 (p=3e-5).
- **Wall time:** local 0.145 s vs dense linear 0.147 s and MLP 0.206 s.
- **Matched budgets:** local counted forward MACs 2.76M; compute-matched dense sees 56 examples (F1 0.378 linear / 0.228 MLP, 0.007–0.010 s). Wall-matched dense linear sees 1,315 examples (F1 0.8568, PA 0.6036, BCE 0.0582); wall-matched dense MLP sees 945 examples (F1 0.8397, PA 0.6351, BCE 0.0560).
- **Protocol amendments:** v1 fixed batch 256/6 optimizer steps (underfit; seeds 401–405) and v2 used epoch-checkpoint wall matching (could not fit one batch-8 epoch; seeds 501–505). Both JSONs are preserved; final v3 uses fresh held-out seeds 601–605 and prefix wall matching.

## Evidence after E5 (n=5 held-out seeds 301–305)

- **Capacity/load:** gated local matches one-pass dense linear F1 at every `(K, s)` setting; no accuracy advantage. At K=96 all linear one-pass models drop to F1 ≈0.78 and PA ≈0.48 vs Bayes PA ≈0.85 (the reused-lr MLP falls to F1 0.70/PA 0.23, but dense lr was not re-tuned per config). Gate write cut vs ungated local shrinks from 3.27× at 24 states/8 active to 2.01× at 96 states and 1.58× at 24 states/32 active.
- **Five abrupt switches (20 total):** all learners recover. Gated local recovers in 1,000 steps at θ=0.10 (1,075 at θ=0.05) vs 1,450 ungated; first post-switch F1 is 0.323 vs 0.206; peak error spike is 1.60× vs 2.62× pre-switch; total edge updates are 9.3M vs 61.4M (6.63× cut; θ=0.05: 13.5M, 4.54×).
- **Gradual drift:** accuracy trajectories are identical across θ (pre 0.860, ramp min ≈0.47, post 0.859); the gate cuts pre-drift edge updates 4.58–6.73× and lowers peak error overshoot (1.40–1.58× vs 1.84×).
- **XOR control:** PG-PAN and dense linear are at chance (bit accuracy 0.5015–0.5017, BCE 0.69–0.72); dense MLP-64 reaches 1.000 bit accuracy/exact pattern. Single-layer linear prediction cannot represent non-additive interactions.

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
- Code, seeds, raw JSON, Bayes oracle, negative results, and limitations are public and reproducible (7/7 smoke tests; all experiments CPU-only).
- Prior-art classification is unchanged: predictive-coding associative memories, sparse Hebbian continual learning, recall-gated plasticity, and event-sparse HDC already exist; no priority claim is made.

## Evidence against overclaiming

- No sample-efficiency advantage over tuned one-pass dense baselines; no wall-clock advantage (dense is much faster at this scale); no established write advantage over minibatch Adam; no energy or hardware measurement.
- Calibration is worse than both dense baselines and worse than the ungated local learner at the base task.
- Dense output evaluation and dense `W` storage remain; natural data, deep stacks, compositional generalization, non-additive targets, and long temporal dependencies are untested; the E5 XOR control fails as predicted.
- E3 still shows a large gap to the exact Bayes reference under heavy noise; E5 shows the same at high K (96 states), where all one-pass learners are far below Bayes.
- E5 shares the same additive synthetic generator family and reuses E4 hyperparameters across the load sweep, so it does not establish robustness outside that family or optimality of dense baselines at every load.
- E6 uses static 8×8 handwritten digit images converted to sparse pixel events (top-16 pixels); it is a proxy eventization, not real event-camera or temporal sparse-event data. It has only 10 classes, 450 test examples per seed, arbitrary class codes, and n=5 seeds. The dense batch-size/lr grid and wall-matching definition were amended after dev-only diagnostics, with fresh held-out seeds used for the final result.
- Compute-matched dense baselines use an analytic forward+backward MAC estimate; the sparse local counter excludes output evaluation, sigmoid/update, and Python overhead. Dense batch execution is far more efficient per counted FLOP, so this comparison is not a practical-compute win.

## Decision

**Bounded falsification cycle complete — pivot to H05/H07.** E5 and E6 are complete. No robust advantage over tuned dense baselines survived on synthetic stress tests or the natural eventized digit task; the only surviving effects are narrow, comparator-internal mechanism observations relative to ungated local learning on synthetic additive streams (plus the E2/E5 gate recovery behavior). PG-PAN is not presented as an efficient alternative to backpropagation or as a scaling architecture. Publish the negative/mechanism report and move to the next hypotheses (H05: relational/hyperdimensional associative computation; H07: morphogenetic/developmental associative automata) as allowed by [[ROADMAP]].

## Cycle 3 status (post-v0.4.0, 2026-12-22)

After the negative E6 verdict, the program opened Cycle 3 under a stricter target: at matched or greater capability, ≤20% of a tuned baseline on every measured resource axis (≥80% reduction across the board), via a genuinely different architecture and a language/compiler/hardware mapping only if justified. Stage 0 completed the gate, harness (`src/freefall_origin/resources.py`), and R0 baseline calibration. **Stage 1 (2026-12-22):** H05 RVSEE and H07 PREC were killed under pre-registered rules (`docs/STAGE1_PROTOCOL.md`). **H08 RHEM** (`docs/STAGE1_PROTOCOL_H08.md`, fresh held-out 711–715) is the first narrow Stage 1 survivor: fixed phase-interference sparse memory with no training scenes reached F1/PA 1.000 vs codebook-aware dense MLP-64 0.9749 and raw MLP-64 0.8755, with 0.0009 s training, 68.0 MB peak RSS, 12,288 model bytes, and 1.636 µs/sample. It still fails the strict 80% gate on inference wall (0.454), inference CPU (quantized), and parameters/model bytes (0.407); energy is unmeasured. It is a toy exact-codeword mechanism with HRR/VSA/phase-coding prior art, not a general capability claim; next is Stage 2 scaling/noisy-input/varied-task testing (see `docs/STAGE1_RESULTS.md`, `docs/CYCLE3_PLAN.md`).

## History: Cycle 0 assessment (superseded on efficiency claims)

The original Cycle 0 note said: "The project produced a reproducible, honestly bounded mechanism-level result and a public-ready research package... a new combination of known principles, with a small measured efficiency/adaptation effect on a synthetic task," and cited being "within 0.0015 F1 of a parameter-matched MLP-64 and far cheaper in algorithmic forward MACs (13.3×) and writes (4.6× vs ungated; 61.7× vs dense)." Those numerical comparisons remain reproducible against their original 20-epoch baselines, but E4 shows they do not survive tuned one-pass dense baselines; the Cycle 0 efficiency interpretation is withdrawn. The original decision was "Continue for one more cycle, conditionally" pending compute-matched baselines and a natural task.
