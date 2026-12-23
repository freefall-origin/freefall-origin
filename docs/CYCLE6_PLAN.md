# Cycle 6 — Fast & Compact Learning Lab (FCLL): sample-efficient and parameter-efficient conventional training (plan + Stage 0 + Stage 1 + Stage 2 protocol)

**Status:** Stage 0 core testbed and dev sanity complete (seeds 60–62 only; `docs/STAGE0_RESULTS_FCLL.md`). **Stage 1 depth-coverage diagnostic completed on fresh held-out seeds 761–765:** both fixed models label **`coverage_not_supported`** (protocol registered before held-out in commit `a9b4fd1`; no amendments; raw `results/fcll_stage1_results.json`; write-up `docs/STAGE1_RESULTS_FCLL.md`). Near-depth exact accuracy improved only +0.134 (Transformer, 0.128→0.263) and +0.150 (MLP, 0.116→0.266), below all pre-registered criteria; depth-5 extrapolation 0.131/0.125. **Stage 2 data-vs-steps scaling diagnostic protocol registered** (`fcll-stage2-scaling-v1`, fresh held-out 771–775, dev 60–62; dev diagnostic all arms `not_supported` for both models — Transformer `data15` near 0.281→0.453 (+0.172), MLP `data15` 0.323→0.339 (+0.016); no held-out run yet; [`STAGE2_PROTOCOL_FCLL.md`](STAGE2_PROTOCOL_FCLL.md)). No Stage 2 mechanism modification selected; no H15; no capability/efficiency claim; energy `null`; H14/H13/H08/H05/H07 killed.**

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

Diagnostics: examples/steps to accuracy threshold, final eval accuracy/loss, parameter count, model bytes, training wall/CPU/RSS, update writes; linear representation probes, unit-deletion ablations, and isolated-child timing are now implemented in `fcll_baselines.py` / `experiments/run_fcll_stage1.py` and registered in [`STAGE1_PROTOCOL_FCLL.md`](STAGE1_PROTOCOL_FCLL.md). Stage 0 runs on dev seeds only and makes no capability claim. Stage 0 output: greeting sanity solved (not evidence); rule induction partially learned by Transformer (eval 0.359, held-out rule 0.214) vs MLP near chance (0.026); commands seen/renamed ~0.81–0.89 but unseen depth 0.156 for both; details and caveats in [`STAGE0_RESULTS_FCLL.md`](STAGE0_RESULTS_FCLL.md).

## Stage 1 — depth-coverage diagnostic (pre-registered)

Fixed question: at 480 training examples (30 epochs, batch 32, Adam lr 0.003, fixed models), does training on depths 0–4 (`cover`) versus depths 0–2 (`std`) raise fresh near-depth (3–4) and depth-5 extrapolation exact accuracy? Primary model `tiny_transformer`, replication `dense_mlp`; dev seeds 60–62 only, held-out seeds 761–765 untouched until registration commit. Labels: `coverage_supported` (near gain ≥ 0.20, near cover ≥ 0.80, extrap cover ≥ 0.50), `coverage_partial` (near gain ≥ 0.20 only), `coverage_not_supported` otherwise. Official dev diagnostic (not held-out): both `coverage_not_supported` (near gain +0.146 Transformer, +0.161 MLP; cover near 0.302/0.323; cover extrap 0.161/0.130). Held-out run is single-shot, command and amendments log in [`STAGE1_PROTOCOL_FCLL.md`](STAGE1_PROTOCOL_FCLL.md); energy `null`.

**Held-out result (fresh seeds 761–765, n=5; one run, 20 isolated children, 329.3 s; [`STAGE1_RESULTS_FCLL.md`](STAGE1_RESULTS_FCLL.md), raw `results/fcll_stage1_results.json`): both models `coverage_not_supported`.** `tiny_transformer`: `std` near 0.128 → `cover` 0.263 (paired +0.134), extrap 0.056 → 0.131, seen 0.916 → 0.859, train exact 0.982 → 0.712. `dense_mlp`: near 0.116 → 0.266 (+0.150), extrap 0.031 → 0.125, seen 0.897 → 0.853, train exact 0.890 → 0.629. All three criteria (near gain ≥0.20, near cover ≥0.80, extrap cover ≥0.50) failed for both models; thresholds unchanged after dev/held-out. Exploratory probes and ablations in the results doc. No Stage 2 modification selected; no H15; no capability/efficiency claim. Next work would require a new narrow pre-registered diagnostic.

## Stage 2 — data-vs-steps scaling diagnostic (pre-registered; held-out pending)

Fixed question: is the Stage 1 near/extrapolation failure explained by too few unique training examples or too few optimizer steps? Arms (all depths 0–4, batch 32, Adam lr 0.003): `base` 480×30 (450 steps; identical to Stage 1 `cover`), `data30_1ep` 14,400×1 (450 steps; fixed-step data diversity), `steps4` 480×120 (1,800 steps; step-only control), `data4` 1,920×30 (1,800 steps), `data15` 7,200×8 (1,800 steps; primary). Same fixed models; fresh held-out **771–775** (unused before registration), dev 60–62 only; labels per arm `supported/partial/not_supported` using near paired gain ≥0.20, near ≥0.80, extrap ≥0.50; no threshold changes after dev/held-out. Protocol: [`STAGE2_PROTOCOL_FCLL.md`](STAGE2_PROTOCOL_FCLL.md). Held-out pending; energy `null`.

## Staging

- **Stage 1 — pre-registered diagnostic protocol (completed; negative/inconclusive).** One narrow question before held-out: does training-depth coverage (adding depths 3–4 at fixed 480-example budget) close the near-depth and depth-5 extrapolation gap for the fixed conventional baselines? Protocol and diagnostic labels in [`STAGE1_PROTOCOL_FCLL.md`](STAGE1_PROTOCOL_FCLL.md); held-out 761–765 run once; result both `coverage_not_supported` ([`STAGE1_RESULTS_FCLL.md`](STAGE1_RESULTS_FCLL.md)). No threshold change, no threshold invented after inspection; no Stage 2 modification is selected.
- **Stage 2 — data-vs-steps scaling diagnostic (pre-registered; held-out pending).** One narrow question: too few unique examples or too few optimizer steps? Protocol and thresholds in [`STAGE2_PROTOCOL_FCLL.md`](STAGE2_PROTOCOL_FCLL.md); dev diagnostic (60–62, Colab CPU runtime, 30 children, 486.9 s) all arms `not_supported` for both models (Transformer `data15` near 0.281→0.453, +0.172 <0.20; `steps4` train exact 0.983 but near 0.312; MLP `data15` near 0.323→0.339), thresholds unchanged; fresh held-out 771–775 not run yet; no Stage 2 mechanism modification selected.
- **Stage 3 — modification (only after a specific bottleneck is confirmed).** Pre-register one modification of conventional training at a time, compared with matched-data/matched-compute conventional baseline on fresh held-out seeds. Candidate directions (prioritized by Stage 1, not assumed to work): task-distribution meta-learning/curriculum for few-shot speed; memory/computation split (retrieval/fact table + small dense network) for parameters; conditional/sparse modular training to cut large-model update cost; optimizer/schedule/architectural inductive-bias tweaks. Define success criteria (e.g., examples/steps-to-threshold and parameter/bytes/resource gates) before running; report failures honestly. No 80%-everything requirement unless separately pre-registered.
- **Stage 4 — scaling (only after a Stage 3 narrow win).** Separate pre-registered scaling protocol on larger tasks/models with fresh seeds, resource and energy measurement; no scaling claim from laptop-only results.

## Non-claims

Continues to preserve H14/H13/H08/H05/H07 as killed; no reinterpretation. This is a narrow synthetic learning-mechanics study; meta-learning, retrieval/memory, modular/sparse computation, parameter-efficient training, and curriculum learning are established prior art — no novelty, frontier, AGI, human-level, or 80% claim is made. Energy is unmeasured on the CPU-only laptop.
