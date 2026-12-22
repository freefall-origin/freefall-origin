# Architecture and scope

## PG-PAN v0.1: the smallest falsifiable unit

```
 sparse events x_t (k active bits)
          |
          v
   z_i = b_i + sum_{j active} W_ij       (event-sparse forward pass)
          |
          v
   p_i = sigmoid(z_i)
          |
   target y_i (during training/teacher phase)
          |
          v
   residual e_i = y_i - p_i
          |
          v
   gate: update row i only if |e_i| > theta
          |
          v
   W_ij <- W_ij + eta * e_i * x_j     (only active columns j)
   b_i  <- b_i  + eta * e_i
```

There is one matrix `W` (D x D) and one bias vector `b` (D). The same matrix stores the predictive associations used at inference and is the only long-term memory. There is no hidden layer, no backward sweep, no optimizer moment buffers, and no replay buffer in this minimal unit.

### Design commitments

1. **Computation and plasticity share an event currency.** An input bit that is zero contributes nothing to the forward pass or to updates. An output unit whose residual is below `theta` contributes no update. In a conventional dense layer every output unit is evaluated and every weight receives a gradient on every example.
2. **Local error.** Row `i` of `W` is changed using only its own residual `e_i` and the active input event vector. No error is transported from later layers.
3. **Associative memory.** `W` is a hetero-associative predictive memory. A cue pattern partially activates rows; the output is the predicted next pattern.
4. **Stated scope.** The single-layer form is a controlled test bed, not a proposal for general intelligence. Deep stacks, recurrent traces, sparse connectivity, quantized weights, and neuromorphic mapping are future work and are not claimed as validated here.

## What is different from known work

- The update is a logistic delta rule on the active rows, which is classical. The forward sparse gather is standard event-driven computation. Error-thresholded updates resemble dead-zone/selective updates and surprise-gated plasticity. The hypothesis under test is narrower: **one precision gate on the postsynaptic residual can reduce both communication and plasticity cost while retaining the ability to respond when the environment changes.** This is a new combination of known principles (see the vault note `NOVELTY_ASSESSMENT.md`), not a claim of a new primitive.
- The experiment explicitly measures accuracy, calibration, synaptic writes, algorithmic operations, and adaptation after a hidden rule switch. E4 adds fairness checks against tuned one-pass dense Adam baselines, learning curves, a matched counted-MAC budget, and matched CPU wall time. On the tested task these checks remove the efficiency claim over dense baselines: tuned dense baselines match or beat PG-PAN on accuracy and calibration and are much faster in wall time. The surviving observations are mechanism-level (one-pass local learning reaches the same accuracy plateau; the gate cuts writes relative to ungated local learning and reopens after a rule switch at a calibration cost).

## Planned (unvalidated) multiple-layer form

A future PG-PAN block would contain several predictive layers. Each layer would predict its own next state from sparse events arriving from the layer below and from lateral/recurrent associations. Residual events would be the only signals passed upward and the only signals gating local updates. Eligibility traces would provide temporal credit assignment. None of that multi-layer system is implemented or evaluated through v0.4.

## Not claimed

- No general intelligence, language, vision, or reasoning capability.
- No claim that PG-PAN is a fundamentally new computational primitive yet.
- No claim of lower CPU wall time, practical compute, or write cost relative to tuned dense backpropagation: E4 finds tuned one-pass dense baselines are ~12–16× faster in measured CPU wall time and perform fewer scalar optimizer writes per pass at batch 256 than PG-PAN's per-sample edge updates.
- No claim that one-layer local prediction replaces deep feature learning.
