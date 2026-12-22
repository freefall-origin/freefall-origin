# FreeFall Origin — PG-PAN minimal prototype

**Status:** research prototype · **Version:** 0.2.0 · **License:** Apache-2.0 (code) / CC-BY-4.0 (docs)

FreeFall Origin is an open research program investigating computational foundations for artificial intelligence that are not simply another Transformer, scaled language model, or minor neural-network variant. This repository contains a minimal, reproducible prototype and its fairness tests.

It tests one narrow principle: **precision-gated predictive associative computation** (working name **PG-PAN**). A sparse event vector is mapped to predictions through a local predictive matrix; a unit emits a weight update only when its prediction error exceeds a threshold. Memory and computation share the same matrix. There is no backpropagation, no separate optimizer state, and no deep error transport.

> **Honest scope (updated after E4).** This is not a validated general AI architecture and it has **no demonstrated efficiency advantage over tuned dense backpropagation baselines**. On a synthetic sparse-event prediction task, a one-pass dense Adam baseline with a development-tuned learning rate matches or slightly beats PG-PAN, is better calibrated, and is over an order of magnitude faster in CPU wall time. See [docs/RESULTS.md](docs/RESULTS.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Latest fairness result — E4 (held-out seeds, n = 5)

Task: predict the next sparse 8-of-128 event pattern from a noisy cue in a random 24-state cycle with 15% random jumps and 16%/2.4% cue drop/add noise. Models have ~16.5k parameters. Local η and dense Adam lr were selected on development seeds 0–2, then evaluated on held-out seeds 101–105.

| Model | Training | Test F1 | Exact pattern accuracy | Test BCE | Train wall time |
|---|---|---|---|---|---|
| PG-PAN local, selected θ=0.05, η=0.01 | 1 online pass | 0.8610 ± 0.0053 | 0.8364 ± 0.0035 | 0.0908 | 2.2 s |
| PG-PAN local, primary θ=0.05, η=0.05 | 1 online pass | 0.8595 ± 0.0048 | 0.8284 ± 0.0061 | 0.0897 | 2.0 s |
| Dense linear, tuned one-pass Adam (lr=0.035) | 1 epoch (25k examples) | 0.8604 ± 0.0053 | 0.8341 ± 0.0045 | 0.0809 | 0.13 s |
| Dense MLP-64, tuned one-pass Adam (lr=0.035) | 1 epoch (25k examples) | 0.8612 ± 0.0059 | 0.8401 ± 0.0041 | 0.0783 | 0.17 s |

What this shows, including the negative result:

- **No accuracy or calibration advantage.** Tuned one-pass dense baselines match or slightly beat PG-PAN on F1 and exact pattern accuracy and clearly beat it on BCE (0.078–0.081 vs 0.090–0.091). The selected gated local learner is not statistically distinguishable from one-pass MLP on F1 (paired difference −0.00014, p=0.61) and is worse on pattern accuracy (p=0.060) and BCE (p<1e-5).
- **No wall-clock advantage.** Dense one-pass training took 0.13–0.17 s vs 2.0–2.2 s for the local learner (~12–16× faster). At matched ~1.9 s wall time, dense baselines trained for 10–14 epochs and reached F1 0.8605/0.8612, above the primary local learner (p=0.019 / 0.0094).
- **What survives as a mechanism observation.** A one-pass local rule without backprop reaches roughly the same accuracy plateau on this task. Residual gating cuts edge writes relative to the *ungated local learner* (3.27× at selected θ=0.05, η=0.01; 4.62× at primary θ=0.05, η=0.05) and reopens after an unannounced rule switch, recovering to 90% of pre-switch F1 in 1,000 steps vs 1,500 ungated (E2), with ~5× fewer writes post-switch.
- **Write accounting is comparator-dependent.** Dense minibatch Adam (batch 256, 98 optimizer steps) performs ~1.62M parameter-value writes per pass (~4.85M with moment buffers), fewer scalar writes than PG-PAN's 6.64M–9.40M edge updates. The gate's write saving is internal to per-sample local learning, not a demonstrated advantage over minibatch Adam.
- **Counted MACs overstate practical efficiency.** Matched to ~30.7M counted training MACs, dense baselines see only ~625 examples and underfit badly (F1 0.49 linear / 0.10 MLP) but still run in 0.04–0.05 s. The sparse counter excludes local output evaluation, sigmoid/update and Python overhead, and ignores dense batch throughput.

The earlier Cycle 0 comparison against 20-epoch dense baselines (PG-PAN F1 0.8595 vs MLP 0.8610; 13.3× counted forward-MAC reduction) is preserved in [docs/RESULTS.md](docs/RESULTS.md) for reproducibility, but it is not evidence of sample or practical efficiency. E4 supersedes that interpretation.

## Repository map

```
src/freefall_origin/      Generator, PG-PAN learner, dense baselines, metrics
experiments/              E1–E4 scripts and table generator
results/                  Raw JSON outputs + generated tables.md
docs/                     Architecture, math, protocol, results, limitations, assessment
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
python experiments/run_e4_fairness.py
python experiments/summarize.py
```

Total runtime on a laptop CPU is a few minutes. All seeds and hyperparameters are recorded in the scripts and in `results/*.json`.

## What is stable, experimental, or unvalidated

- **Stable:** data generator, metrics, PG-PAN learner, baseline scripts, experiment outputs, and the E4 negative fairness findings in this repository.
- **Experimental:** the gate threshold rule, its write-saving effect relative to ungated local learning, and its transient reopening after a rule switch on synthetic event streams.
- **Not demonstrated:** an accuracy, sample-efficiency, wall-clock, write, energy, or hardware advantage over tuned dense backpropagation; vision, language, speech, reinforcement learning, natural datasets, or any claim of general intelligence.
- **Open questions:** stress tests across capacity/overlap and multiple or gradual shifts (E5), a natural eventized task (E6), exact theory of the dead-zone calibration trade-off, deeper local stacks, and hardware realization.

## Citation

```bibtex
@software{freefall_origin_pgpan_2026,
  title  = {FreeFall Origin: PG-PAN Minimal Prototype},
  author = {{FreeFall Origin contributors}},
  year   = {2026},
  note   = {Open research prototype, version 0.2.0},
  url    = {https://github.com/freefall-origin/freefall-origin}
}
```

The public repository is live at https://github.com/freefall-origin/freefall-origin (organization: `freefall-origin`).

## Contributing and governance

Start with [CONTRIBUTING.md](CONTRIBUTING.md). We welcome falsification attempts, replications, theory, and alternative-mechanism issues. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [ROADMAP.md](docs/ROADMAP.md).

**FreeFall Origin — Open Research. Fundamental Innovation. Reproducible Intelligence.**
