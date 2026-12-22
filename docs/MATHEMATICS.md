# Mathematical foundations (PG-PAN v0.1)

## Objects

- Input event vector `x in {0,1}^D`, usually with `k = ||x||_0 << D`.
- Target vector `y in {0,1}^D` (for the synthetic task, a clean sparse codeword).
- Local predictive matrix `W in R^{D x D}`, bias `b in R^D`.
- Logits `z = W x + b`, probabilities `p_i = sigma(z_i)`.
- Residual `e_i = y_i - p_i`.
- Gate `g_i = 1[|e_i| > theta]` for `theta >= 0`.
- Learning rate `eta > 0`.

## Forward pass

For the sparse event encoder used here, `x_j = 0` for inactive events, so

```
z_i = b_i + sum_j W_ij x_j = b_i + sum_{j in S(x)} W_ij .
```

The exact forward work is `k D` multiply-adds plus `D` sigmoid evaluations. A dense matrix-vector product would cost `D^2` multiply-adds. The ratio is `D / k` for the weighted sum (here `128 / 9.6 ≈ 13.3`). Output evaluation is still dense in the prototype; no savings are claimed for the `D` sigmoid evaluations.

## Local update

For each output row `i`, the prototype applies

```
W_i <- W_i + eta * g_i * e_i * x^T
b_i <- b_i + eta * g_i * e_i
```

Only active columns `j in S(x)` are touched. The number of synaptic writes per example is

```
writes_t = |{i : |e_i| > theta}| * ||x_t||_0 .
```

If `theta = 0`, all rows update and writes are `D * k` per example. The full dense update equivalent is `D^2` per example.

Relation to gradients: for a single linear logistic unit, `d/dz_i BCE(y_i, p_i) = p_i - y_i = -e_i`. Thus for `g_i = 1`, the update is online gradient descent on the per-output binary cross-entropy. With `theta = 0` this is an online logistic regression with tied independent output units (not a softmax classifier). The gate is a discontinuous dead-zone modification: rows with small residual are not updated.

## What is established vs. conjectural

**Established (given the definitions):**

- For fixed `W,b`, the forward pass computes the same mathematical function as the dense linear layer for any input `x`; sparsity changes the implementation cost, not the function class.
- For `theta = 0`, the update equals the gradient step for the sum of independent binary cross-entropies on the current example.
- The per-row updates are independent except for their shared inputs; the loss is convex in each row separately for fixed others.
- If `x` has `k` active bits, forward MACs scale as `O(kD)` and writes as `O(|E_t| k)` where `E_t` is the number of rows passing the gate. Dense equivalents are `O(D^2)`.
- A positive threshold `theta` creates a dead zone in which small residuals produce no correction. Consequently the fixed point need not satisfy `E[e]=0`; a nonzero residual bias and higher calibration error are expected near convergence. This is an accuracy/calibration cost, not a free lunch.

**Conjectural / future analysis:**

- A global convergence proof for the discontinuous stochastic approximation on correlated, nonstationary event streams is not given here. Under a decaying threshold and standard step-size conditions, one expects convergence to a neighborhood of a stationary point, but the radius and transient behavior need formal treatment.
- The synthetic task has a finite-state generator with additive noise; it does not establish behavior on natural data with high-order dependencies or non-additive structure.
- Capacity of the `D x D` matrix for overlapping patterns, and the effect of sparse connectivity or quantization, are not characterized here.
- The relation between gate threshold, event sparsity, and conditional entropy rate is an interpretation/hypothesis, not a theorem proved in this repository.

## Generative model and Bayes reference (E1)

States `s in {0,...,K-1}`, sparse codewords `c_s in {0,1}^D` with `||c_s||_0 = s_bits`. At each step, cue `x` is generated from `c_s` by dropping each active bit with probability `p_drop` and adding each inactive bit with probability `p_add`. With probability `p_jump`, the next state is uniform over `K`; otherwise it is `nxt(s)`, where `nxt` is a random single cycle. The target is `c_{s'}`.

The Bayes reference in the experiment uses the exact posterior over `s` given `x` and the known transition matrix to choose the most probable next codeword. It is an upper reference for a predictor that knows the generator, not a baseline that a learner can exceed by construction.

## Complexity summary

| Quantity | PG-PAN v0.1 | Dense linear layer | Dense MLP-64 |
|---|---|---|---|
| Parameters | `D^2 + D` = 16,512 | `D^2 + D` = 16,512 | 16,576 |
| Forward MACs / sample | `kD` ≈ 1,229 | `D^2` = 16,384 | `2DH` = 16,384 |
| Backward pass | none | dense | dense |
| Long-term state | `W, b` | `W, b` | two weight matrices, biases |
| Update writes / sample | `abs(E_t) * k` | dense equivalent `D^2` | dense equivalent |
| Persistent optimizer state | none | Adam moments | Adam moments |
| Training passes in E1 | 1 online pass | 20 epochs | 20 epochs |
| Training passes in E4 (tuned one-pass comparison) | 1 online pass | 1 epoch | 1 epoch |
| Dense Adam scalar writes per E4 pass (batch 256) | n/a (local per-sample writes counted as edge updates) | ~1.62M parameter writes; ~4.85M incl. moments | ~1.63M; ~4.88M incl. moments |
