# Cycle 6 — Conventional Training Mechanics and Controlled Testbed (draft plan)

**Status:** draft plan only (2026-12-23). No H15 hypothesis, protocol, implementation, or run exists yet; no result or capability claim.

**Starting point:** H14 LCC is killed at Stage 1B (`killed_stage1_resource_failed`, `docs/STAGE1_RESULTS_H14.md`). H05/H07/H08/H13 remain killed. User direction: fall back to the conventional approach (dense backprop-trained networks), try to modify/improve it, build a new ideal controlled environment for it, and get to the root of how models learn and are trained.

## Why focus on training mechanics

Previous cycles mostly tested alternative architectures/mechanisms against dense baselines and were killed by pre-registered resource rules. Cycle 6 studies the conventional training process itself under full observability: not another architecture, but where learning comes from and what limits it.

Root questions (to be narrowed to one pre-registered hypothesis):
1. **Data / coverage:** is the limiting factor the training distribution and coverage of compositional structure rather than model capacity?
2. **Optimization:** are optimizer/schedule/initialization/curvature the bottleneck (learning speed, stability, phase transitions), independent of information?
3. **Representation / architecture:** when do hidden units form the right intermediate features, and does depth/width/attention inductive bias help or hurt learning of composition?
4. **Interference / retention:** how does sequential or multi-task training overwrite earlier structure (forgetting/plasticity loss), and what modification reduces it?

## What "ideal environment" means here

"Controlled testbed", not an easy problem:
- Synthetic data-generating process with an exact oracle/minimal mechanism and controllable difficulty (depth, input dimension, noise, data coverage).
- Deterministic CPU runs (seeded), fast enough for many fresh seeds and complete learning curves.
- Full trajectory logging (per-step train/test loss and accuracy, sample efficiency, gradient/weight statistics, representation probes, ablation of learned hidden units) — not just final accuracy.
- Conventional baselines (dense MLP and tiny Transformer trained with backprop + Adam/SGD) are the subject of study, tuned and reported fairly; no strawman baseline.
- Fresh seed ranges reserved for Cycle 6: **dev 60–62**, **held-out 761–765** (unused in earlier cycles; 731–735 H13-only, 741–745 H14-only).
- CPU-only host; energy remains unmeasured (`null`) unless instrumentation exists; no frontier/novelty/80% claim.

## Proposed staging

- **Stage 0 — testbed + sanity (no capability claim).** Build and validate the controlled environment, oracle, baseline training loops, diagnostics, and smoke tests on dev seeds only. Candidate testbed: **Compositional Circuit Lab** — small Boolean/compositional circuit tasks (depth 2–4, exact oracle, depth/renaming splits), dense MLP/tiny Transformer with backprop, logging learning curves, sample efficiency, linear probes of hidden representations, and unit ablations (does the model learn the mechanism or a shortcut?). Alternative candidate testbeds: modular arithmetic/grokking, sequence recall/copy with length splits. Choose one before registering any Stage 1 protocol.
- **Stage 1 — pre-registered diagnostic protocol.** After Stage 0, register one narrow question from the list above with fixed tasks, seeds, metrics, baselines, and analysis plan; run on fresh held-out seeds and publish honest curves and negative results. No threshold changes after inspection.
- **Stage 2 — modification (only if Stage 1 identifies a specific bottleneck).** Pre-register one modification to conventional training (e.g., curriculum/data coverage, optimizer/schedule, auxiliary objective, architectural inductive bias, regularization) compared with a matched-compute, matched-data conventional baseline on fresh held-out seeds. Define success criteria and resource accounting before the run; report failures honestly. No 80%-everything requirement unless separately pre-registered.

## Non-claims

Continues to preserve H14/H13/H08/H05/H07 as killed; no reinterpretation. This is a narrow synthetic training-mechanics study; conventional backprop is not novel and no novelty/frontier/AGI/80% claim is made. Energy is unmeasured on the CPU-only laptop.
