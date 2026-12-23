# Limitations, threats to validity, and failure modes

The prototype is deliberately small. The following limitations bound every claim in this repository.

## Task and data

- All synthetic experiments use one generator family: additive sparse-event streams with cue drop/add noise and first-order random-cycle mappings. It is not a natural dataset.
- The generator is additive and first-order; higher-order temporal dependencies and compositional structure are not representable by the linear predictor. E5's XOR control confirms that local and dense linear models stay at chance (50.2% bit accuracy) while an MLP-64 reaches 100%.
- E3 varies only corruption probabilities from the same generator. E5 varies capacity/load, switch frequency, and gradual drift, but still inside the synthetic generator family.
- E6 adds one natural-data check: scikit-learn's bundled UCI 8×8 handwritten digits (1,797 images) converted to 16-of-128 binary pixel events. The eventization is a proxy applied to static images, not real event-camera or temporal sparse data; there are only 10 classes, 450 test examples per seed, arbitrary sparse class codes, and n=5 seeds. It is not a vision benchmark.
- Training supplies the clean next pattern as a target. This is a supervised prediction setup, not purely unsupervised predictive coding.

## Model

- Only a single-layer linear predictor is implemented. The multi-layer, recurrent, or deep PG-PAN architecture discussed in the notes is a proposal and is not validated.
- The model cannot represent non-additive interactions (for example XOR-like relations) without feature expansion or hidden units.
- The forward pass still evaluates all `D` output logits. Sparse-event savings apply to the input gather and to updates, not to output evaluation. With dense inputs the forward saving vanishes.
- `W` is stored as a dense matrix in the prototype; space is `O(D^2)`. Sparse or low-rank storage was not tested.
- No quantization, neuromorphic hardware, or energy measurement was performed. MAC counts are software counters, not joules.

## Learning rule and threshold

- The threshold gate is a hard dead zone. It creates a residual bias and worsens calibration (BCE increases from 0.0793 to 0.1088 as theta rises from 0 to 0.10 in E1).
- A fixed threshold has no uncertainty estimate and no guarantee of robustness under high noise or changing error scale. Performance under heavy corruption falls well below the Bayes reference.
- No convergence proof is provided for the discontinuous stochastic update on correlated streams. Optimal step sizes and thresholds are problem-dependent.
- Gating is applied to the magnitude of the residual only. Other surprises (likelihood, margin, Bayesian surprise, uncertainty) were not tested.

## Experimental comparison

- E6 is a single small natural eventized task. Its dense baselines were tuned over batch size and lr on dev seeds 0–2, and two earlier E6 protocol variants (fixed batch 256; epoch-checkpoint wall matching) are preserved but superseded. The final held-out seeds 601–605 are fresh, but the task itself was designed during the project and is not a leaderboard benchmark.
- E1–E5 use synthetic streams; E6 is the only natural-data check and uses a proxy eventization.
- E1 dense baselines use 20 epochs of Adam while PG-PAN makes one pass. E4 closed this gap with development-seed-tuned one-pass dense Adam baselines (lr 0.035): tuned one-pass linear (F1 0.8604, pattern accuracy 0.8341) and MLP-64 (F1 0.8612, 0.8401) match or slightly beat PG-PAN (selected θ=0.05, η=0.01: F1 0.8610, 0.8364; primary θ=0.05, η=0.05: F1 0.8595, 0.8284). PG-PAN has no demonstrated sample-efficiency advantage.
- Write accounting depends on the comparator. Gating cuts edge writes 3.27× at base load relative to the ungated local learner, shrinking to 1.58× at high active-bit load (E5); across five abrupt switches it cuts total edges 4.54–6.63×, and 4.58–6.73× pre-drift under gradual drift (E5). However, a dense one-pass minibatch Adam baseline (batch 256, 98 steps) performs ~1.62M parameter-value writes per pass (~4.85M including both Adam moment buffers), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. On E6, local makes ~0.826M edge updates vs ~2.79M parameter writes for the tuned batch-8 dense baseline, but dense batch-256 would make only ~99k parameter writes. Any "write advantage" claim is limited to sparsity inside the local per-sample learner, depends on the comparator, and is not established against tuned dense minibatch training.
- E4's dense baselines were tuned on development seeds 0–2 and evaluated on seeds 101–105, so the tuning is fair on these streams. It remains only one task family and one set of baseline architectures.
- We did not implement or benchmark modern Hopfield networks, hyperdimensional computing, spiking neural networks, reservoir computers, or other alternative architectures on this task. Prior-art claims are therefore limited to the external literature reviewed.
- Only two dense backprop baselines, one task family, and five held-out seeds per experiment are reported. The paired differences are statistically detectable partly because the same seeds are reused; small absolute effects should not be over-interpreted.
- The Bayes reference is a non-learned oracle that uses the exact generator; it is an upper interpretive reference, not a deployable baseline.

## Adaptation and continual learning

- E5 shows the write-saving and recovery effects survive five abrupt switches (4.54–6.63× fewer total edge updates; mean recovery 1,000–1,075 vs 1,450 steps) and gradual drift (4.58–6.73× fewer pre-drift edge updates; lower error overshoot), relative to ungated local learning. It also shows the gate write cut shrinks with active-bit load (3.27× at 8 active bits to 1.58× at 32) and that all one-pass learners degrade sharply at K=96 states (PA ≈0.48 vs Bayes ≈0.85).
- E5's capacity sweep reuses E4-selected hyperparameters (`η=0.01`, dense `lr=0.035`) across all load settings rather than re-tuning per config; this is a protocol choice, not a per-config optimum. Dense MLP performance at K=96 in particular may reflect the reused one-pass learning rate and should not be read as a PG-PAN accuracy win.
- E2 and E5 test only hard switches or linear drift in a first-order transition map. They are not general continual-learning benchmarks: no long natural task sequence, no forgetting measure over many tasks, and no natural distribution shift.
- Recovery resolution is bounded by the 500-step evaluation block. The 1,000-step vs 1,500-step difference across all five seeds is suggestive, not a precise adaptation-time law.
- No safety or failure detection guarantees are offered. A learner can adapt to harmful changes as readily as to benign ones.

## Wall-clock and scale

- On this tiny CPU task, Python loop overhead dominates. E4 measured tuned one-pass dense baselines at 0.13–0.17 s vs 2.0–2.5 s for the local learner, a ~12–16× dense wall-clock advantage; at matched ~1.9 s wall time, dense baselines reached F1 0.8605–0.8612 vs 0.8595 for the primary local learner. E1's "1.2–1.5× local wall-time saving" compared against an under-tuned 20-epoch baseline and is not a robust efficiency result. The ~13× counted MAC reduction does not translate to wall-clock or practical compute savings.
- E4's compute-matched dense comparison (equal counted training MACs, ~625 examples) leaves the dense baselines badly underfit (F1 0.49/0.10) but is ~40× faster in wall time. MAC counters exclude local output evaluation, sigmoid/update/Python overhead, and dense batch throughput, so they are not a substitute for matched wall-clock or hardware measurements.
- The prototype has not been tested on GPUs, multi-core parallelism, batched vectorization, or low-power hardware.

## Resource measurement and Cycle 3 Stage 0 (R0)

- R0 is harness calibration on the existing E6 models, not a new architecture or candidate result.
- Energy is not instrumented on this CPU-only laptop: training/inference energy fields are `null` with recorded reasons and block a full gate `pass` (`docs/CYCLE3_PLAN.md`).
- Wall/CPU times come from a shared laptop host and vary with load. R0 mitigates this with isolated child processes, an unmeasured warm-up, repeated trials, and medians with raw spreads, but a final gate `pass` needs a quiet/dedicated environment and more repetitions.
- Absolute process peak RSS includes loaded runtimes/imports (NumPy/SciPy/scikit-learn vs PyTorch): R0's 167 MB (local) vs 577 MB (dense) gap is dominated by runtime footprint, while training RSS deltas were 0.14–0.28 MB and model bytes ~66 kB for all three. Report absolute peak RSS next to RSS delta, model bytes, and environment metadata.
- Logical forward-MAC and update-write counters are self-reported, exclude overhead, and are not physically equivalent across stacks (E4/E6). They are supporting descriptors, not physical compute or energy.
- Capability parity must pass before resource ratios are interpreted; missing or unmeasured axes yield `incomplete`, never `pass`. The only candidate tested under the Cycle 3 harness so far is H08 RHEM, a narrow exact-codeword synthetic mechanism: it survives the Stage 1 screen rule but fails the strict 80% gate, and no frontier-relevant capability has been tested under the gate.

## Cycle 3 Stage 1 limits (H05/H07/H08 screens)

- H05 dense baselines failed the unseen role–filler split (test pairs disjoint from train), so parity is weak and the task is a toy proxy; the candidate also failed the pre-registered inference-timing rule.
- H07 PREC was a one-pass gated readout with a small pre-registered tuning grid; it matched GRU but not MLP.
- H08 RHEM is engineered for PREC-1's exact 4-of-64 codewords and decodes them by exact packed-key lookup; it is not a general classifier/reasoner, and its phase/holographic mechanism overlaps known HRR/VSA/phase-coding prior art. The codebook-aware dense baseline is fairer than raw MLP but grid-limited (~0.975 F1). RHEM survives the Stage 1 rule on the synthetic task but still fails the strict 80% gate on inference wall (ratio 0.454), parameters/model bytes (0.407), and quantized inference CPU; energy is unmeasured. It is a narrow mechanism signal requiring Stage 2 scaling, noisy-input, and varied-task tests before any general claim.
- Stage 2 RHEM-F (`src/freefall_origin/rhem2.py`, `docs/STAGE2_PROTOCOL_H08.md`) ran on held-out seeds 721–725 and was **killed** (`killed_stage2_capability_parity_failed`): parity passed in 7/8 conditions but failed `noise_erase75_S0` (F1 0.6349 vs best dense baseline 0.6635, gap 0.0286 > 0.01); strict 80% gate failed in all 8 conditions (inference wall ratios 0.461–0.867, model bytes 0.237–0.528, quantized inference CPU, energy unmeasured). Training wall/RSS reductions were large but insufficient; see `docs/STAGE2_RESULTS.md`. No scaling of RHEM follows.
- Stage 3 FFL v0.1 (`lang/`) is an exploratory Python/NumPy-hosted prototype validated bit-identical to the RHEM-F reference on dev seed 30 only; it has no native/C backend, has been tested on one mechanism, and makes no speedup, energy, memory, or frontier claim. Because Stage 2 failed, the pre-declared condition for Stage 3 performance work (Stage 2 survival + broad resource result) is not met.
- Windows `process_time()` has ~15.6 ms granularity, so sub-15 ms inference CPU is noisy/zero; wall time and energy caveats apply. No language/compiler performance claim is made.

## Cycle 4 H13 GCPC Stage 1 limits (2026-12-23; killed at Stage 1B)

- RuleWorld is a tiny constructed synthetic domain (4-token strings, 6 position/equality primitives, designed splits). GCPC v0.1 has a fixed hand-designed unit family matching those primitives (local routing votes + depth-1 equality splits); its 1.000 held-out accuracy is not evidence of general learning, natural-language reasoning, or open-ended creativity. The candidate's generation is a fit-time enumeration of 9,330 programs of length ≤5 over the learned units, compiling a 24-entry shortest-permutation table; it does not search beyond length 5 or discover concepts outside the 24 permutations.
- The Stage 1B kill is timing-sensitive: `unseen_pairs` failed only on mean inference wall ratio 1.246 > 1.10 vs dense_mlp, driven by one seed-735 outlier (11.13 µs/sample) while four seeds were 1.13–1.16 µs/sample (dense_mlp 2.3–2.8 µs). The pre-registered mean-based rule is binding; no post-hoc threshold change or rerun was done. A future pre-registered protocol could use robust aggregation and a dedicated host with fresh seeds.
- `training_examples` and `training_data_bytes` are 1.00 by protocol design (same raw data for all models), so the strict 80% "everything" gate cannot pass on those axes; energy is unmeasured (`null`) on the CPU-only laptop. `inference_cpu_seconds_per_sample` was often 0 in raw measurements (Windows `process_time()` granularity), making CPU-ratio diagnostics coarse.
- Absolute peak RSS includes interpreter/runtime imports (NumPy candidate vs PyTorch baselines), so the ~0.08× RSS ratios mostly reflect runtime footprint, not model memory; model bytes and logical counters are reported separately. Logical MACs/update writes are self-reported and not physically equivalent across stacks.
- H13 is killed at Stage 1 under the registered protocol; this does not validate alternative aggregation/statistics on the same held-out seeds and does not justify Stage 2, scaling, language/backend, or hardware work.

## Novelty and interpretation

- The mechanism is a combination of known ingredients: local delta/Hebbian learning, sparse event-driven computation, predictive coding, and error-gated plasticity. It is not claimed as a new fundamental computational principle.
- The valid narrow claim after E6 is a mechanism observation: on controlled additive sparse-event streams, one-pass local learning reaches roughly the same accuracy plateau as tuned one-pass dense Adam without backprop; a residual threshold cuts local writes relative to ungated local learning, reduces error overshoot, and speeds recovery across abrupt switches and gradual drift, at a measurable calibration cost. E4 removes any claim of sample-efficiency or practical efficiency advantage over tuned dense baselines; E5 finds no accuracy advantage under load or drift and confirms failure on non-additive XOR; E6 finds tuned dense linear/MLP match or beat PG-PAN on the natural eventized digit task with no decisive wall-time penalty. PG-PAN is not shown to be a viable replacement for deep learning, and the program pivots to H05/H07 rather than scaling it.
