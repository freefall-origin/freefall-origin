# Cycle 6 Stage 0 — FCLL testbed sanity (dev seeds 60–62)

**Run date:** 2026-12-23. **Status:** `stage0_dev_sanity_only_no_capability_claim`. **Raw results:** `results/fcll_stage0_dev.json`. **Plan:** [`docs/CYCLE6_PLAN.md`](CYCLE6_PLAN.md). **Code:** `src/freefall_origin/fcll.py`, `src/freefall_origin/fcll_baselines.py`, `experiments/run_fcll_stage0.py`; smoke tests `tests/test_smoke.py` (21/21 pass).

## Status and scope

Stage 0 built the first **Fast & Compact Learning Lab (FCLL)** testbed and ran fixed-config sanity baselines on **dev seeds 60–62 only**. No H15 hypothesis or pre-registered Stage 1 protocol exists yet; **held-out seeds 761–765 were not touched**; no tuning, capability gate, or performance claim is made. All numbers below are dev sanity diagnostics.

FCLL is a controlled synthetic mini-language testbed for studying conventional backprop training. It has an exact oracle, seeded deterministic generation, controllable difficulty, and full learning-curve/resource logging. The two conventional models are the **subject** of study, not a strawman: dense MLP (pooled encoder + per-token MLP decoder) and tiny encoder–decoder Transformer, both trained with backprop + Adam.

## Tasks (seed 60–62; exact oracle known)

| Task | Train | Eval splits | Notes |
|---|---|---|---|
| `greeting_sanity` | 12 greeting prompts → `hi` | `eval`: 4 prompts, including unseen prompt words | **Sanity only**, never evidence of understanding |
| `rule_induction` | 256 episodes, k=3 demos, 4 training rules | `eval`: 64 new episodes on training rules; `eval_unseen_rule`: 64 episodes on held-out rule | 3-letter words from 4-letter alphabet; rules: reverse, rotate_left, rotate_right, swap_first_two; held-out rule: swap_last_two |
| `compositional_commands` | 384 expressions, depths 0–2 | `seen`: 64 at depths 0–2; `unseen`: 64 at depths 3–4; `renamed`: 64 at depths 0–2 with leaf words deranged | Prefix language: `repeat` (2/3), `reverse`, `then`; 6 leaf words; exact interpreter |

Data shapes (seed 60): rule input max length 28, output 4 (incl. EOS); command train input/output max 7/10, unseen-depth input/output max 23/17. `input_bytes` for rule train = 65,536; command train = 52,224.

## Fixed Stage 0 configs (not tuned)

- Common: CPU, 1 thread, Adam, weight decay 0, `max_len` 96, `d_model` 48, Transformer 1 encoder + 1 decoder layer, 4 heads, `ff` 96; MLP hidden 96.
- Greeting: 12 epochs, batch 16, lr 0.01. Rule: 40 epochs, batch 32, lr 0.003. Commands: 30 epochs, batch 32, lr 0.003.
- Per-epoch diagnostics: train loss; eval exact/token accuracy and loss for every split; steps/epochs to 0.95/0.99; parameters, model bytes (`4 × params`), dataset examples/bytes, examples seen, logical update writes (`steps × params × 3`), wall/CPU time and sampled RSS via `ResourceMonitor`; energy is `null` (not instrumented on this CPU-only laptop).

## Dev sanity results (mean ± sd over seeds 60, 61, 62)

### Accuracy

| Task | Model | Train exact | Eval exact (primary) | Other eval exact | Seeds reaching 0.95 |
|---|---|---:|---:|---|---:|
| `greeting_sanity` | tiny_transformer | 1.000 ± 0.000 | `eval` 1.000 ± 0.000 | — | 3/3 (mean epoch 1.33) |
| `greeting_sanity` | dense_mlp | 1.000 ± 0.000 | `eval` 1.000 ± 0.000 | — | 3/3 (mean epoch 1.33) |
| `rule_induction` | tiny_transformer | 0.553 ± 0.093 | `eval` 0.359 ± 0.056 | `eval_unseen_rule` 0.214 ± 0.027 | 0/3 |
| `rule_induction` | dense_mlp | 0.043 ± 0.003 | `eval` 0.026 ± 0.027 | `eval_unseen_rule` 0.026 ± 0.015 | 0/3 |
| `compositional_commands` | tiny_transformer | 0.977 ± 0.009 | `seen` 0.891 ± 0.026 | `unseen` 0.156 ± 0.013; `renamed` 0.891 ± 0.013 | 0/3 |
| `compositional_commands` | dense_mlp | 0.893 ± 0.013 | `seen` 0.839 ± 0.027 | `unseen` 0.156 ± 0.022; `renamed` 0.812 ± 0.013 | 0/3 |

Token accuracy for rule induction: Transformer 0.538 (`eval`) / 0.406 (held-out rule); MLP 0.299 / 0.328. Command token accuracy: Transformer 0.865/0.272/0.918 (seen/unseen/renamed); MLP 0.794/0.325/0.817. No seed reached 0.95 on any rule-induction or command split.

### Size and resource diagnostics

| Task | Model | Params | Model bytes | Steps | Train examples | Examples seen | Logical update writes | Wall s (mean) | CPU s (mean) | Peak RSS MB (mean) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `greeting_sanity` | tiny_transformer | 53,972 | 215,888 | 12 | 12 | 192 | 1,942,992 | 0.692 | 0.391 | 459.3 |
| `greeting_sanity` | dense_mlp | 16,820 | 67,280 | 12 | 12 | 192 | 605,520 | 0.036 | 0.031 | 459.5 |
| `rule_induction` | tiny_transformer | 53,002 | 212,008 | 320 | 256 | 10,240 | 50,881,920 | 6.039 | 6.010 | 479.6 |
| `rule_induction` | dense_mlp | 15,370 | 61,480 | 320 | 256 | 10,240 | 14,755,200 | 0.830 | 0.823 | 479.8 |
| `compositional_commands` | tiny_transformer | 53,681 | 214,724 | 360 | 384 | 11,520 | 57,975,480 | 6.660 | 6.625 | 481.0 |
| `compositional_commands` | dense_mlp | 16,385 | 65,540 | 360 | 384 | 11,520 | 17,695,800 | 1.224 | 1.229 | 481.3 |

**Resource caveats:** wall time is whole-call `ResourceMonitor` wall time (includes per-epoch evaluation); optimizer-loop-only wall means were 0.302 s (MLP 0.018), 4.246 s (0.583), and 3.796 s (0.717) for greeting/rule/commands Transformer (MLP in parentheses). The seed-60 greeting Transformer run took 1.81 s due to first-run PyTorch/thread startup, versus 0.13–0.14 s for seeds 61–62. Peak RSS is nearly identical between models because it is measured in-process and dominated by the ~460 MB PyTorch/OS baseline; it cannot resolve model-specific memory. Stage 1 resource comparison needs isolated child processes, repeated timing, and energy instrumentation (otherwise energy remains `null` and any strict gate can only be fail/incomplete).

## What Stage 0 establishes (and what it does not)

- **Testbed works and is non-saturated.** Greeting sanity is trivially solved as intended and is **not** evidence. Rule induction is only partially learned by the fixed Transformer (0.359 on training-rule eval, 0.214 on the held-out rule, 0/3 seeds near threshold), while the fixed MLP is near chance (0.026). Command learning reaches high train accuracy (0.977/0.893) and ~0.84–0.89 on seen/renamed splits, but both models collapse to 0.156 exact on unseen depths 3–4. This provides clear, measurable gaps for a pre-registered Stage 1 diagnostic.
- **Renaming vs depth.** Commands with deranged leaf words stay near seen accuracy (Transformer 0.891, MLP 0.812), while unseen compositional depth fails for both. The hard axis in this prototype is depth generalization, not leaf renaming.
- **No held-out result, no capability claim.** Only dev seeds 60–62 were run; the fixed configs were not tuned. Stage 0 does not establish fast/few-shot learning, adult-like understanding, parameter-efficiency superiority, novelty, or 80% resource reduction. Conventional dense backprop and the Transformer/MLP baselines are established prior art.
- **Not yet implemented:** representation probes and unit/representation ablations (required before or as part of the Stage 1 protocol); isolated-child resource timing; energy measurement. Stage 1 must be pre-registered before any held-out seed (761–765) is generated or run, with one narrow question, fixed tasks/metrics/tolerances/baselines, and kill criteria.

## Reproduce

```powershell
python experiments/run_fcll_stage0.py   # dev seeds 60-62 only; writes results/fcll_stage0_dev.json
python tests/run_tests.py               # 21/21 smoke tests
```
