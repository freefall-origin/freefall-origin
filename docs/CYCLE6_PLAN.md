# Cycle 6 — Fast & Compact Learning Lab (FCLL): sample-efficient and parameter-efficient conventional training (plan + Stage 0)

**Status:** Stage 0 core testbed implemented and dev sanity run on seeds 60–62 only (`docs/STAGE0_RESULTS_FCLL.md`, `results/fcll_stage0_dev.json`; smoke tests 21/21). **No H15 hypothesis or pre-registered Stage 1 protocol exists yet; held-out seeds 761–765 have not been touched; no tuning or capability claim.**

**Starting point and user goals:** H14 LCC is killed at Stage 1B (`killed_stage1_resource_failed`, `docs/STAGE1_RESULTS_H14.md`). H05/H07/H08/H13 remain killed. User direction: return to the conventional backprop-trained approach, make it learn much faster (not thousands of training epochs), understand faster (adult-human analogy as motivation), scale from there, and solve the parameter/size and large-model training cost problem.

## Two separate problems to measure

1. **Learning speed / sample efficiency:** how many examples/steps (and wall time) a from-scratch conventional model needs to reach a criterion on a new task, and whether it generalizes to unseen compositions/tasks.
2. **Parameter / size efficiency:** trainable parameters, model bytes, training memory, and update work; whether facts/memory can be separated from computation, modules trained selectively, or irrelevant capacity avoided.

A method can help one and hurt the other, so every candidate reports both. "Says Hi" alone is only a sanity milestone (a tiny model can fit a greeting in one example; not evidence of understanding). The adult-human analogy is motivation only; the measurable target is few-example/few-step learning on unseen tasks from a controlled miniature language/rule distribution.

## What "ideal environment" means here

- Synthetic miniature-language/compositional environment with an exact oracle/known generative rules and controllable difficulty (vocabulary, grammar depth, number of demonstrations, noise, unseen task/language splits).
- Deterministic CPU runs (seeded), fast enough for many fresh seeds and complete learning curves.
- Full trajectory logging: per-step train/test loss/accuracy, examples-to-threshold, sample efficiency, parameter count/bytes, training wall/CPU/RSS, representation probes and ablations; energy remains `null` on this CPU-only laptop.
- Conventional baselines (dense MLP/tiny Transformer trained with backprop + Adam/SGD) are the subject of study, tuned fairly; no strawman.
- Fresh seed ranges reserved for Cycle 6: dev 60–62, held-out 761–765 (unused in earlier cycles; 731–735 H13-only, 741–745 H14-only).

## Proposed Stage 0 — Fast & Compact Learning Lab (FCLL) testbed

Controlled mini-language lab with at least three task families:
- **Greeting sanity:** from-scratch character/token model maps simple inputs to greetings/responses ("Hi" etc.) from few examples — smoke/sanity only, never counted as evidence.
- **Few-shot rule induction:** learn a hidden mapping from k demonstrations and apply it to an unseen query; Stage 0 has 4 training rules + 1 held-out rule, 3-letter words, 3 demos.
- **Compositional commands/greetings:** held-out compositions/depths/renamings; exact oracle; measure generalization gap.

Diagnostics: examples/steps to accuracy threshold, final eval accuracy/loss, parameter count, model bytes, training wall/CPU/RSS, update writes; **representation probes and unit ablations are not implemented yet** and are required before or as part of the Stage 1 protocol. Stage 0 runs on dev seeds only and makes no capability claim. Stage 0 output: greeting sanity solved (not evidence); rule induction partially learned by Transformer (eval 0.359, held-out rule 0.214) vs MLP near chance (0.026); commands seen/renamed ~0.81–0.89 but unseen depth 0.156 for both; details and caveats in [`STAGE0_RESULTS_FCLL.md`](STAGE0_RESULTS_FCLL.md).

## Staging

- **Stage 1 — pre-registered diagnostic protocol.** Register one narrow question before held-out: where is the bottleneck for fast learning (data coverage/curriculum vs optimizer/initialization vs architecture/representation vs task-distribution meta-learning)? Fixed tasks, seeds, metrics, baselines, analysis plan; fresh held-out 761–765; publish honest curves and negative results; no threshold changes after inspection.
- **Stage 2 — modification (only if Stage 1 identifies a specific bottleneck).** Pre-register one modification of conventional training at a time, compared with matched-data/matched-compute conventional baseline on fresh held-out seeds. Candidate directions (prioritized by Stage 1, not assumed to work): task-distribution meta-learning/curriculum for few-shot speed; memory/computation split (retrieval/fact table + small dense network) for parameters; conditional/sparse modular training to cut large-model update cost; optimizer/schedule/architectural inductive-bias tweaks. Define success criteria (e.g., examples/steps-to-threshold and parameter/bytes/resource gates) before running; report failures honestly. No 80%-everything requirement unless separately pre-registered.
- **Stage 3 — scaling (only after a Stage 2 narrow win).** Separate pre-registered scaling protocol on larger tasks/models with fresh seeds, resource and energy measurement; no scaling claim from laptop-only results.

## Non-claims

Continues to preserve H14/H13/H08/H05/H07 as killed; no reinterpretation. This is a narrow synthetic learning-mechanics study; meta-learning, retrieval/memory, modular/sparse computation, parameter-efficient training, and curriculum learning are established prior art — no novelty, frontier, AGI, human-level, or 80% claim is made. Energy is unmeasured on the CPU-only laptop.
