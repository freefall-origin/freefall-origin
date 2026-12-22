# FreeFall Origin — PG-PAN minimal prototype

**Status:** research prototype · **Version:** 0.1.0 · **License:** Apache-2.0 (code) / CC-BY-4.0 (docs)

FreeFall Origin is an open research program investigating computational foundations for artificial intelligence that are not simply another Transformer, scaled language model, or minor neural-network variant. This repository contains the first minimal, reproducible experiment in that program.

It tests one narrow principle: **precision-gated predictive associative computation** (working name **PG-PAN**). A sparse event vector is mapped to predictions through a local predictive matrix; a unit emits a weight update only when its prediction error exceeds a threshold. Memory and computation share the same matrix. There is no backpropagation, no separate optimizer state, and no deep error transport.

> **Honest scope.** This is not a validated general AI architecture. It is a mechanism-level prototype on a synthetic sparse-event prediction task. See [docs/RESULTS.md](docs/RESULTS.md) for measured numbers, costs, and limitations.

## Demonstrated result (held-out seeds, n = 5)

Task: predict the next sparse 8-of-128 event pattern from a noisy cue in a random 24-state cycle with 15% random jumps and 16%/2.4% cue drop/add noise. Models have ~16.5k parameters.

| Model | Test F1 | Exact pattern accuracy | Updates per sample | Approx. training wall time |
|---|---|---|---|---|
| PG-PAN local, gate θ=0.05 | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 6.64M edge writes total | 5.0 s |
| Dense linear, Adam, 20 epochs | 0.8605 ± 0.0052 | 0.8348 ± 0.0042 | dense | 6.2 s |
| Dense MLP-64, Adam, 20 epochs | 0.8610 ± 0.0053 | 0.8388 ± 0.0037 | dense | 7.8 s |
| Exact Bayes reference (known generator) | 0.8639 ± 0.0064 | 0.8545 ± 0.0058 | n/a | n/a |

What this shows:

- **No accuracy advantage.** PG-PAN is statistically slightly worse than the dense MLP (F1 −0.0015, exact pattern accuracy −0.0103; paired t-test p≈0.012 and 0.017). It costs about 1% exact pattern accuracy and gives worse BCE than the baselines.
- **Algorithmic efficiency.** Active-input forward MACs fall ≈13.3× relative to a dense 128×128 layer (30.7M vs 409.6M across training). At θ=0.05, local edge writes fall ≈4.6× relative to ungated local updates (≈61.7× vs a dense all-edge update). CPU wall time falls only 1.2–1.5× because Python loop overhead dominates at this tiny scale.
- **Surprise gating.** Under an unannounced transition-rule switch, the gate opens transiently (mean |error| ≈1.76×) and the model recovers to 90% of pre-switch F1 in 1,000 steps, versus 1,500 for ungated local learning, with ≈5× fewer writes.
- **Generalization.** Under unseen corruption levels, performance degrades gracefully; the gate does not hurt. The gap to the exact Bayes reference grows under heavy corruption (see `results/tables.md`).

## Repository map

```
src/freefall_origin/      Generator, PG-PAN learner, baselines, metrics
experiments/              Reproducible E1/E2/E3 scripts and table generator
results/                  Raw JSON outputs + generated tables.md
docs/                     Architecture, math, experiment protocol, results, limitations
tests/                    Fast smoke tests
```

## Reproduce

Requires Python ≥3.10 with `numpy`, `scipy`, `torch` (CPU is sufficient).

```powershell
python -m pip install -r requirements.txt
python tests/run_tests.py
python experiments/run_e1_prediction.py
python experiments/run_e2_switch.py
python experiments/run_e3_robustness.py
python experiments/summarize.py
```

Total runtime on a 4-core laptop CPU is a few minutes. All seeds and hyperparameters are recorded in the scripts and in `results/*.json`.

## What is stable, experimental, or unvalidated

- **Stable:** data generator, metrics, PG-PAN learner, baseline scripts, and experiment outputs in this repository.
- **Experimental:** the gate threshold rule and event-driven efficiency claims, limited to the synthetic task and two-dimensional sparse event streams.
- **Not yet demonstrated:** vision, language, speech, reinforcement learning, natural datasets, large-scale continual learning, neuromorphic hardware, or any claim of general intelligence.
- **Open questions:** scaling to structured natural data, exact theoretical characterization of the gate's accuracy/calibration trade-off, comparison to modern Hopfield/HDC networks, and hardware realization.

## Citation

```bibtex
@software{freefall_origin_pgpan_2026,
  title  = {FreeFall Origin: PG-PAN Minimal Prototype},
  author = {{FreeFall Origin contributors}},
  year   = {2026},
  note   = {Open research prototype, version 0.1.0},
  url    = {https://github.com/freefall-origin/freefall-origin}
}
```

The public repository is live at https://github.com/freefall-origin/freefall-origin (organization: `freefall-origin`).

## Contributing and governance

Start with [CONTRIBUTING.md](CONTRIBUTING.md). We welcome falsification attempts, replications, theory, and alternative-mechanism issues. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [ROADMAP.md](docs/ROADMAP.md).

**FreeFall Origin — Open Research. Fundamental Innovation. Reproducible Intelligence.**
