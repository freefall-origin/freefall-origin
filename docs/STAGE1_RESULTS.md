# Cycle 3 Stage 1 — H05/H07 screening results (2026-12-22)

Protocol: `docs/STAGE1_PROTOCOL.md` (pre-registered before runs). Seeds: dev 0–2, held-out 701–705; isolated child per model × seed; 3 timed trials; energy not instrumented. **These are small screening runs, not frontier-model results and not progress to the 80% gate.**

## Verdicts

- **H05 RVSEE — killed by pre-registered Stage 1 rule (`killed_stage1_resource_rule`).** RVSEE solved held-out compositional role–filler retrieval perfectly (1.000 on all seeds), while tuned dense baselines barely learned (dense linear 0.036, MLP-64 0.026). Resources were far lower for training time, CPU, RSS, parameters, model bytes and logical counters, but **inference wall per sample was 1.163× dense linear** (limit 1.10×), and this is a toy proxy where dense baselines failed to generalize. Energy unmeasured.
- **H07 PREC — killed by capability parity (`killed_capability_parity_failed`).** PREC reached top-4 F1 0.3936 vs tuned dense MLP-64 0.8674 (and dense GRU-64 0.3910); parity tolerance was 0.01 F1. PREC matched GRU, not MLP. No capability claim; no Stage 2.

## H05 RVSEE (held-out seeds 701–705, mean)

| Model | Accuracy | Train wall s | Train CPU s | Peak RSS MB | Infer µs/sample | Params | Model bytes |
|---|---|---|---|---|---|---|---|
| RVSEE | 1.0000 | 0.0005 | 0.00 | 44.6 | 2.10 | 144 words | 1,152 |
| Dense linear | 0.0360 | 0.694 | 1.241 | 465.6 | 1.83 | 6,228 | 24,912 |
| Dense MLP-64 | 0.0260 | 2.613 | 4.631 | 466.8 | 3.59 | 33,996 | 135,984 |

Candidate/baseline ratios vs dense linear: model bytes 0.046, parameters 0.023, training wall ~0.001, logical training MACs/writes 0, but inference wall 1.163 and inference CPU quantized (0 s baseline tick). Gate report: `fail` on inference axes; energy unmeasured. Raw: `results/h05_rvsee_results.json`.

## H07 PREC (held-out seeds 701–705, mean)

| Model | Top-4 F1 | Exact PA | BCE | Train wall s | Train CPU s | Peak RSS MB | Infer µs/sample | Params | Model bytes |
|---|---|---|---|---|---|---|---|---|---|
| PREC | 0.3936 | 0.1080 | 0.1730 | 0.528 | 0.306 | 74.3 | 40.74 | 10,939 | 54,240 |
| Dense MLP-64 | 0.8674 | 0.7020 | 0.0525 | 1.314 | 2.431 | 481.3 | 3.30 | 20,864 | 83,456 |
| Dense GRU-64 | 0.3910 | 0.1440 | 0.1442 | 6.879 | 13.00 | 487.6 | 23.42 | 11,776 | 47,104 |

Dev-selected configs: PREC α=0.3, η=0.08, θ=0.05; MLP lr=0.01, 16 epochs; GRU hidden=32, lr=0.01, 16 epochs. PREC had lower training wall/CPU and smaller model than MLP, but far lower capability and ~12× slower inference. Raw: `results/h07_prec_results.json`.

## Caveats

- H05 dense baselines failed held-out role–filler combinations (test pairs were disjoint from train pairs), so capability parity is weak and the task is a toy proxy; a fairer follow-up needs an amendment or codebook-aware baseline.
- H07 tuning grid may favour MLP over GRU; PREC's one-pass gated readout underfit. Killed by pre-registered rule; look at multi-pass/larger readout only as a new pre-registered screen.
- Windows `process_time()` has ~15.6 ms granularity, so sub-15 ms inference CPU may be 0 or noisy; wall time is the usable timing axis at this scale. Energy is not measured. Shared host timing noisy.
- No language/compiler work was started: both candidates were killed, so Stage 3 is not justified.
