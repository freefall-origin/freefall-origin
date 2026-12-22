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

- Dense baselines use 20 epochs of Adam; PG-PAN makes one pass. This is an online/sample-efficiency comparison, not a matched-FLOP or matched-examples comparison for the best achievable baseline accuracy. Additional MLP epochs could improve or overfit; a full learning-curve comparison is left for follow-up.
- We did not implement or benchmark modern Hopfield networks, hyperdimensional computing, spiking neural networks, reservoir computers, or other alternative architectures on this task. Prior-art claims are therefore limited to the external literature reviewed.
- Only two dense backprop baselines, one task family, and five held-out seeds per experiment are reported. The paired differences are statistically detectable partly because the same seeds are reused; small absolute effects should not be over-interpreted.
- The Bayes reference is a non-learned oracle that uses the exact generator; it is an upper interpretive reference, not a deployable baseline.

## Adaptation and continual learning

- E2 uses a single abrupt rule switch and a single recovery threshold (90% of pre-switch F1). It is not a general continual-learning benchmark: no long task sequence, no forgetting measure over many tasks, no natural distribution shift.
- Recovery resolution is bounded by the 500-step evaluation block. The 1,000-step vs 1,500-step difference across all five seeds is suggestive, not a precise adaptation-time law.
- No safety or failure detection guarantees are offered. A learner can adapt to harmful changes as readily as to benign ones.

## Wall-clock and scale

- On this tiny CPU task, Python loop overhead dominates: training wall-time savings are only about 1.2–1.5× despite much lower MAC counts. The algorithmic efficiency result should not be presented as a measured wall-clock or energy speedup at scale.
- The prototype has not been tested on GPUs, multi-core parallelism, batched vectorization, or low-power hardware.

## Novelty and interpretation

- The mechanism is a combination of known ingredients: local delta/Hebbian learning, sparse event-driven computation, predictive coding, and error-gated plasticity. It is not claimed as a new fundamental computational principle.
- The result supports a narrow claim: on this controlled task, a residual threshold can cut writes by roughly 4.6× (relative to ungated local learning) with a small (~0.1 percentage point F1) difference and a measurable calibration cost, while retaining fast adaptation after a rule switch. It does not show that PG-PAN is a viable replacement for deep learning.
