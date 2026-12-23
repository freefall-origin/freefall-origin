# Cycle 3 Stage 1 — H05/H07/H08 screening results (2026-12-22)

Protocols: `docs/STAGE1_PROTOCOL.md` (H05/H07; dev 0–2, held-out 701–705) and `docs/STAGE1_PROTOCOL_H08.md` (H08 RHEM; dev 0–2, fresh held-out 711–715). Isolated child per model × seed; 3 timed trials; energy not instrumented. **These are small screening runs on synthetic tasks, not frontier-model results and not progress to the 80% gate.**

## Verdicts

- **H05 RVSEE — killed by pre-registered Stage 1 rule (`killed_stage1_resource_rule`).** RVSEE solved held-out compositional role–filler retrieval perfectly (1.000 on all seeds), while tuned dense baselines barely learned (dense linear 0.036, MLP-64 0.026). Resources were far lower for training time, CPU, RSS, parameters, model bytes and logical counters, but **inference wall per sample was 1.163× dense linear** (limit 1.10×), and this is a toy proxy where dense baselines failed to generalize. Energy unmeasured.
- **H07 PREC — killed by capability parity (`killed_capability_parity_failed`).** PREC reached top-4 F1 0.3936 vs tuned dense MLP-64 0.8674 (and dense GRU-64 0.3910); parity tolerance was 0.01 F1. PREC matched GRU, not MLP. No capability claim; no Stage 2.
- **H08 RHEM — survives the Stage 1 screen as a narrow synthetic-task mechanism signal (`survives_stage1_screen_energy_unmeasured`); full 80% gate `fail`.** Fixed phase-interference memory with sparse winner-take-all readout reached held-out top-4 F1 **1.000** and exact pattern accuracy **1.000** on all 5 fresh seeds (711–715), vs tuned dense MLP-64 **0.8755** and codebook-aware MLP-64 **0.9749** (GRU 0.3836). Training wall ~0.0009 s (no training scenes), peak RSS 68.0 MB, 12,288 model bytes, inference 1.636 µs/sample. It passes the pre-registered Stage 1 rule (capability parity, ≥1.5× physical reduction on training time/RSS/inference wall, no axis worse than the codebook-aware comparator), **but the strict 80% gate still fails** on inference wall (ratio 0.454), parameters/model bytes (ratio 0.407) and quantized inference CPU (0/0 mapped to 1.0); energy is `null`. It is a toy, exact-codeword phase-holography mechanism with prior art (HRR/VSA/phase coding), not a general intelligence claim. Next: Stage 2 scaling/varied-task checks only.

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

## H08 RHEM (fresh held-out seeds 711–715, mean)

Protocol: `docs/STAGE1_PROTOCOL_H08.md` (registered as commit `156099c` before any held-out run). Mechanism: B=4 random phase banks, averaged phase correlation `W[t,q,j]`, precomputed holographic cleanup tensor `K[t,q,s,c]`, exact packed-uint64 codeword decode, winner-take-all symbol argmax and hard ±8 spike logits; no backprop, no training scenes, zero fitted weights. Model tables: `C` float32 3,072 B + `K` 9,216 B = 12,288 B.

| Model | Top-4 F1 | Exact PA | BCE | Train wall s | Train CPU s | Peak RSS MB | Infer µs/sample | Params | Model bytes |
|---|---|---|---|---|---|---|---|---|---|
| RHEM (B=4) | 1.0000 ± 0.0000 | 1.0000 | 0.0003 | 0.0009 | 0.00 | 68.0 | 1.636 | 3,072 | 12,288 |
| Dense MLP-64 (raw) | 0.8755 ± 0.0096 | 0.7170 | 0.0515 | 1.156 | 2.244 | 481.1 | 3.336 | 20,864 | 83,456 |
| Dense MLP-64 (codebook-aware) | 0.9749 ± 0.0053 | 0.9355 | 0.0195 | 0.944 | 1.841 | 481.8 | 3.656 | 7,552 | 30,208 |
| Dense GRU | 0.3836 ± 0.0226 | 0.1725 | 0.1468 | 5.830 | 11.172 | 487.4 | 19.108 | 11,776 | 47,104 |

Dev-selected baseline configs (seeds 0–2, same grids as H07): all selected lr=0.01, 16 epochs; MLP hidden 64; GRU hidden 32. Primary comparator by held-out capability: `dense_mlp64_cb` (F1 0.9749). Stage 1 ratios vs that comparator: training wall 0.001, training CPU 0.0, peak RSS 0.141, inference wall 0.454, inference CPU 1.0 (0/0 tick), parameters 0.407, model bytes 0.407, training examples/data 0, logical training MACs/writes 0, energy `null`. No axis worse than comparator; Stage 1 survives. **Full 80% gate report: `fail`** on inference wall, inference CPU, parameters, model bytes (all above the 0.20 threshold); energy axes unmeasured. Raw: `results/h08_rhem_results.json`.

## Caveats

- H05 dense baselines failed held-out role–filler combinations (test pairs were disjoint from train pairs), so capability parity is weak and the task is a toy proxy; a fairer follow-up needs an amendment or codebook-aware baseline.
- H07 tuning grid may favour MLP over GRU; PREC's one-pass gated readout underfit. Killed by pre-registered rule; look at multi-pass/larger readout only as a new pre-registered screen.
- H08 RHEM is engineered for exact sparse-codeword recall on PREC-1 and decodes exact codewords by key lookup; it is not a general classifier/reasoner and would need nearest-codeword/noisy-input handling. Its phase/holographic mechanism has related prior art (HRR/VSA/phase coding). The codebook-aware baseline is a fairer comparison than raw MLP but grid-limited (its dev/held-out ~0.97, not 1.0). RHEM still fails the strict 80% gate on inference/model-size axes, and energy is unmeasured; Stage 2 scaling and varied-task tests are required before any broader claim.
- Windows `process_time()` has ~15.6 ms granularity, so sub-15 ms inference CPU may be 0 or noisy; wall time is the usable timing axis at this scale. Energy is not measured. Shared host timing noisy.
- No language/compiler work was started: H05/H07 were killed and H08 is only a narrow Stage 1 survivor requiring Stage 2, so Stage 3 is not justified yet.
