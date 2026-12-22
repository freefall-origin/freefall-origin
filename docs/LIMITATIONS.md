# Limitations, threats to validity, and failure modes

The prototype is deliberately small. The following limitations bound every claim in this repository.

## Task and data

- All experiments use one synthetic sparse-event generator: 24 states, 8-of-128 codewords, independent cue drop/add noise, and a first-order transition map with random jumps. It is not a natural dataset.
- The generator is additive and first-order; higher-order temporal dependencies, compositional structure, and natural signal statistics are untested.
- Training supplies the clean next pattern as a target. This is a supervised prediction setup, not purely unsupervised predictive coding.
- E3 varies only corruption probabilities from the same generator. It does not test transfer to new tasks, symbols, or distributions.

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

- E1 dense baselines use 20 epochs of Adam while PG-PAN makes one pass. E4 closed this gap with development-seed-tuned one-pass dense Adam baselines (lr 0.035): tuned one-pass linear (F1 0.8604, pattern accuracy 0.8341) and MLP-64 (F1 0.8612, 0.8401) match or slightly beat PG-PAN (selected θ=0.05, η=0.01: F1 0.8610, 0.8364; primary θ=0.05, η=0.05: F1 0.8595, 0.8284). PG-PAN has no demonstrated sample-efficiency advantage.
- Write accounting depends on the comparator. Gating cuts edge writes 3.3–4.6× relative to the ungated local learner, but a dense one-pass minibatch Adam baseline (batch 256, 98 steps) performs ~1.62M parameter-value writes per pass (~4.85M including both Adam moment buffers), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. Any "write advantage" claim is limited to sparsity inside the local per-sample learner and does not compare favorably to minibatch Adam.
- E4's dense baselines were tuned on development seeds 0–2 and evaluated on seeds 101–105, so the tuning is fair on these streams. It remains only one task family and one set of baseline architectures.
- We did not implement or benchmark modern Hopfield networks, hyperdimensional computing, spiking neural networks, reservoir computers, or other alternative architectures on this task. Prior-art claims are therefore limited to the external literature reviewed.
- Only two dense backprop baselines, one task family, and five held-out seeds per experiment are reported. The paired differences are statistically detectable partly because the same seeds are reused; small absolute effects should not be over-interpreted.
- The Bayes reference is a non-learned oracle that uses the exact generator; it is an upper interpretive reference, not a deployable baseline.

## Adaptation and continual learning

- E2 uses a single abrupt rule switch and a single recovery threshold (90% of pre-switch F1). It is not a general continual-learning benchmark: no long task sequence, no forgetting measure over many tasks, no natural distribution shift.
- Recovery resolution is bounded by the 500-step evaluation block. The 1,000-step vs 1,500-step difference across all five seeds is suggestive, not a precise adaptation-time law.
- No safety or failure detection guarantees are offered. A learner can adapt to harmful changes as readily as to benign ones.

## Wall-clock and scale

- On this tiny CPU task, Python loop overhead dominates. E4 measured tuned one-pass dense baselines at 0.13–0.17 s vs 2.0–2.5 s for the local learner, a ~12–16× dense wall-clock advantage; at matched ~1.9 s wall time, dense baselines reached F1 0.8605–0.8612 vs 0.8595 for the primary local learner. E1's "1.2–1.5× local wall-time saving" compared against an under-tuned 20-epoch baseline and is not a robust efficiency result. The ~13× counted MAC reduction does not translate to wall-clock or practical compute savings.
- E4's compute-matched dense comparison (equal counted training MACs, ~625 examples) leaves the dense baselines badly underfit (F1 0.49/0.10) but is ~40× faster in wall time. MAC counters exclude local output evaluation, sigmoid/update/Python overhead, and dense batch throughput, so they are not a substitute for matched wall-clock or hardware measurements.
- The prototype has not been tested on GPUs, multi-core parallelism, batched vectorization, or low-power hardware.

## Novelty and interpretation

- The mechanism is a combination of known ingredients: local delta/Hebbian learning, sparse event-driven computation, predictive coding, and error-gated plasticity. It is not claimed as a new fundamental computational principle.
- The valid narrow claim after E4 is a mechanism observation: on this controlled task, one-pass local learning reaches roughly the same accuracy plateau as tuned one-pass dense Adam without backprop; a residual threshold cuts local writes relative to ungated local learning and speeds recovery after a rule switch, at a measurable calibration cost. E4 removes any claim of sample-efficiency or practical efficiency advantage over tuned dense baselines. It does not show that PG-PAN is a viable replacement for deep learning.
