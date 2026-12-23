# FFL — FreeFall Language v0.1 (specification)

**Status:** exploratory Stage 3 enabler prototype, 2026-12-23. Working name; not a published language standard. v0.1 surface syntax is a restricted Python subset parsed with Python's `ast`; the compiler, shape/type checker, resource manifest, and standalone Python/NumPy code generator are implemented in `lang/src/fflang/`.

## Purpose

FFL makes the primitives of the FreeFall architecture path first-class and statically checked:

- **phase interference** (`phase_kernel`),
- **field recall / linear superposition** (`field_recall`),
- **winner-take-all spike readout** (`wta_logits`),
- plus a small set of typed tensor primitives (`matmul`, `transpose`, `cos`, `relu`, `mean`, `sum`, `argmax`, scalar/array arithmetic).

It also emits a static **resource manifest** (stored table bytes, parameter counts, and estimated operation counts) so the same program can be type-checked, compiled, and accounted for under the Cycle 3 resource vocabulary. FFL is a tool, not evidence of resource savings or capability.

## Module syntax (v0.1)

```
shapes = {"B": 4, "T": 4, "C": 12, "D": 64, "N": 400}
params = ["codebook"]
codebook: f32[C, D]
W: f32[T, T, D]

def synth_W(seed: i64) -> f32[T, T, D]:
    return phase_kernel(seed, B, T, D)

def predict(events: f32[N, T, D], query: f32[N, T], W: f32[T, T, D], codebook: f32[C, D]) -> f32[N, D]:
    field = field_recall(W, events, query)
    scores = matmul(field, transpose(codebook))
    return wta_logits(scores, codebook, gain=16.0, offset=8.0)
```

- `shapes` declares positive integer dimensions used in annotations and resource estimates.
- Top-level annotated names (`name: f32[...]`) declare **stored tables**. `params = [...]` marks tables supplied as inputs/parameters (role `param`); other table declarations are `model_table` (e.g. a synthesized table that is stored after fit).
- Functions declare typed arguments and a return type. v0.1 supports straight-line bodies only: simple assignments (optionally annotated), and a final `return`.
- Types: `f32` / `i64` scalars, and `f32[dims...]` / `i64[dims...]` arrays. Shapes are tuples of compile-time integers resolved from `shapes`, integer literals, or constant integer expressions.
- No loops, branches, recursion, decorators, default arguments, varargs, or user-defined higher-order functions in v0.1. No implicit broadcasting between two tensors; scalar-array arithmetic is allowed.

## Builtins and static rules

| Builtin | Signature | Result | Manifest estimate |
|---|---|---|---|
| `phase_kernel(seed, B, T, D)` | `seed: i64`; `B,T,D` compile-time ints | `f32[T,T,D]` | `synthesis_cosines = B*T*T*D`; uses `np.random.default_rng(seed)` with `theta ~ U(0,2π)` |
| `field_recall(W, events, query)` | `W: f32[T,T,D]`, `events: f32[N,T,D]`, `query: f32[N,T]` | `f32[N,D]` | `estimated_macs = N*T*D` |
| `wta_logits(scores, codebook, gain, offset)` | `scores: f32[N,C]`, `codebook: f32[C,D]`, float scalars optional (default 16, 8) | `f32[N,D]` | `comparisons = N*C` |
| `matmul(a, b)` | 2-D `f32` | `f32[M,N]` for `[M,K] @ [K,N]` | `estimated_macs = M*K*N` |
| `transpose(a)` | 2-D `f32` | swapped axes | 0 |
| `cos(x)`, `relu(x)` | `f32` any shape | same shape | `elements = prod(shape)` |
| `mean(x, axis=...)`, `sum(x, axis=...)` | `f32`, axis integer literal | removes axis, `f32` | `elements = prod(shape)` |
| `argmax(x, axis=...)` | `f32`, axis literal | removes axis, `i64` | `elements = prod(shape)` |

Operators `+ - * /` support scalars and same-shape `f32` arrays (scalar-tensor allowed); unary `-` supports scalars. Shape or type mismatches are compile errors with a diagnostic. Seed arithmetic such as `phase_kernel(9_180_000 + seed, B, T, D)` is typed `i64`; dimension arguments must fold to compile-time integers.

## Resource manifest

`compile` emits JSON with:

- `shapes`, `tables` (`name`, `role`, `dtype`, `shape`, `values`, `bytes`), `parameters`, `model_bytes`;
- per-function `args`, `return`, `ops` (named operation, result shape, static estimates), `estimated_macs`.

Table bytes are dtype sizes (`f32` 4 B, `i64` 8 B). Manifest estimates are **static accounting for declared shapes**, not measured runtime, memory, CPU, or energy. Whether a synthesized table is actually stored, and whether the program implements the claimed mechanism, is verified by tests against the reference prototype.

## Runtime semantics (v0.1 NumPy backend)

Generated modules import `fflang.runtime` and contain plain Python functions with annotations stripped. Runtime checks of array shapes are not inserted into generated functions (static checks happen at compile time; prototypes carry lightweight runtime checks only where they are part of the reference implementation).

## Non-goals in v0.1

- No C/native or hardware backend yet; no claim of speedup.
- No sparse event/packed-codeword type, automatic-differentiation/learning primitive, or baseline model library yet.
- No package publication yet; use `python lang/ffl.py ...` from the repository.
