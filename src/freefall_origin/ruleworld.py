"""RuleWorld task family for the pre-registered H13 GCPC Stage 1 screen.

Protocol: docs/STAGE1_PROTOCOL_H13.md (Cycle 4).
States are 4-token strings over {0,1,2,3}; six structural primitives; programs
execute left-to-right. All RNG bases and split sizes are fixed by the protocol.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

ALPHABET = 4
SEQ_LEN = 4
NUM_OPS = 6
MAX_PROGRAM_LEN = 5
PAD_OP = 6  # class index used in padded program arrays (one-hot slot 6)

# RNG bases fixed by docs/STAGE1_PROTOCOL_H13.md section 3.3.
BASE_PROGRAM_SAMPLING = 9_130_000
BASE_TRAIN_INPUTS = 9_131_000
BASE_SEEN_PRIMITIVES = 9_132_000
BASE_SEEN_PAIRS = 9_133_000
BASE_UNSEEN_PAIRS = 9_134_000
BASE_TRIPLES = 9_135_000
BASE_LENGTH4 = 9_136_000
BASE_LENGTH5 = 9_137_000
BASE_RENAMED_INPUTS = 9_138_000
BASE_RENAMED_TOKEN_BIJECTION = 9_139_000
BASE_GEN_RENAMED = 9_140_000

OP_NAMES = (
    "rev",
    "rotL",
    "swap_adj",
    "swap_ends",
    "cond_rev03_rotL",
    "cond_rev01_rotL",
)

# Training programs: 6 singles + 18 same-parity ordered pairs.
SAME_PARITY_PAIRS = tuple(
    (i, j) for i in range(NUM_OPS) for j in range(NUM_OPS) if i % 2 == j % 2
)
MIXED_PARITY_PAIRS = tuple(
    (i, j) for i in range(NUM_OPS) for j in range(NUM_OPS) if i % 2 != j % 2
)
TRAIN_PROGRAMS = tuple((i,) for i in range(NUM_OPS)) + SAME_PARITY_PAIRS

ALL_DISTINCT_STATES = tuple(itertools.permutations(range(ALPHABET)))


def apply_primitive(op: int, x: np.ndarray) -> np.ndarray:
    """Apply one primitive to ``x`` of shape (..., 4); returns a new int64 array."""
    a = np.asarray(x, dtype=np.int64)
    if op == 0:  # rev
        return a[..., [3, 2, 1, 0]]
    if op == 1:  # rotL
        return a[..., [1, 2, 3, 0]]
    if op == 2:  # swap_adj
        return a[..., [1, 0, 3, 2]]
    if op == 3:  # swap_ends
        return a[..., [3, 1, 2, 0]]
    if op == 4:  # cond_rev03_rotL
        eq = a[..., 0] == a[..., 3]
    elif op == 5:  # cond_rev01_rotL
        eq = a[..., 0] == a[..., 1]
    else:
        raise ValueError(f"unknown primitive {op}")
    rev = a[..., [3, 2, 1, 0]]
    rot = a[..., [1, 2, 3, 0]]
    return np.where(eq[..., None], rev, rot)


def execute_program(program: tuple[int, ...] | list[int], x: np.ndarray) -> np.ndarray:
    """Oracle: apply ``program`` left-to-right to ``x`` (shape (..., 4))."""
    out = np.asarray(x, dtype=np.int64)
    for op in program:
        out = apply_primitive(int(op), out)
    return out


def _pack(programs: list[tuple[int, ...]], X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    n = len(X)
    padded = np.full((n, MAX_PROGRAM_LEN), PAD_OP, dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    for k, p in enumerate(programs):
        padded[k, : len(p)] = p
        lengths[k] = len(p)
    return {
        "programs": padded,
        "lengths": lengths,
        "X": np.asarray(X, dtype=np.int64),
        "Y": np.asarray(Y, dtype=np.int64),
    }


def sample_programs(rng: np.random.Generator, length: int, m: int) -> list[tuple[int, ...]]:
    """Sample ``m`` distinct length-``length`` programs via rng.permutation(6**L)."""
    total = NUM_OPS**length
    idx = rng.permutation(total)[:m]
    out: list[tuple[int, ...]] = []
    for raw in idx:
        v = int(raw)
        digits = []
        for _ in range(length):
            digits.append(v % NUM_OPS)
            v //= NUM_OPS
        out.append(tuple(reversed(digits)))
    return out


def _make_split(
    programs: list[tuple[int, ...]],
    inputs: np.ndarray,
    rho: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a split from programs and per-program inputs (m, n_in, 4)."""
    m, n_in, _ = inputs.shape
    X = inputs.reshape(m * n_in, SEQ_LEN).astype(np.int64, copy=True)
    Y = np.empty_like(X)
    for k, p in enumerate(programs):
        sl = slice(k * n_in, (k + 1) * n_in)
        Y[sl] = execute_program(p, X[sl])
    if rho is not None:
        X = np.asarray(rho, dtype=np.int64)[X]
        Y = np.asarray(rho, dtype=np.int64)[Y]
    flat_programs: list[tuple[int, ...]] = []
    for p in programs:
        flat_programs.extend([p] * n_in)
    return _pack(flat_programs, X, Y)


def make_exec_train(seed: int) -> dict[str, Any]:
    """24 training programs x 64 random states = 1,536 examples (program-major order)."""
    rng = np.random.default_rng(BASE_TRAIN_INPUTS + int(seed))
    inputs = rng.integers(0, ALPHABET, size=(len(TRAIN_PROGRAMS), 64, SEQ_LEN))
    return _make_split(list(TRAIN_PROGRAMS), inputs)


def make_exec_split(name: str, seed: int) -> dict[str, Any]:
    """Generate one of the seven pre-registered execution splits."""
    seed = int(seed)
    if name == "seen_primitives":
        progs = [(i,) for i in range(NUM_OPS)]
        rng = np.random.default_rng(BASE_SEEN_PRIMITIVES + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(6, 32, SEQ_LEN)))
    if name == "seen_pairs":
        progs = list(SAME_PARITY_PAIRS)
        rng = np.random.default_rng(BASE_SEEN_PAIRS + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(18, 32, SEQ_LEN)))
    if name == "unseen_pairs":
        progs = list(MIXED_PARITY_PAIRS)
        rng = np.random.default_rng(BASE_UNSEEN_PAIRS + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(18, 32, SEQ_LEN)))
    if name == "triples":
        rng_p = np.random.default_rng(BASE_PROGRAM_SAMPLING + seed)
        progs = sample_programs(rng_p, 3, 36)
        rng = np.random.default_rng(BASE_TRIPLES + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(36, 16, SEQ_LEN)))
    if name == "length4":
        rng_p = np.random.default_rng(BASE_PROGRAM_SAMPLING + seed)
        progs = sample_programs(rng_p, 4, 24)
        rng = np.random.default_rng(BASE_LENGTH4 + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(24, 16, SEQ_LEN)))
    if name == "length5":
        rng_p = np.random.default_rng(BASE_PROGRAM_SAMPLING + seed)
        progs = sample_programs(rng_p, 5, 24)
        rng = np.random.default_rng(BASE_LENGTH5 + seed)
        return _make_split(progs, rng.integers(0, ALPHABET, size=(24, 16, SEQ_LEN)))
    if name == "renamed_unseen_pairs":
        progs = list(MIXED_PARITY_PAIRS)
        rng = np.random.default_rng(BASE_RENAMED_INPUTS + seed)
        inputs = rng.integers(0, ALPHABET, size=(18, 32, SEQ_LEN))
        rho = np.random.default_rng(BASE_RENAMED_TOKEN_BIJECTION + seed).permutation(ALPHABET)
        return _make_split(progs, inputs, rho=rho)
    raise ValueError(f"unknown execution split {name!r}")


EXEC_SPLIT_NAMES = (
    "seen_primitives",
    "seen_pairs",
    "unseen_pairs",
    "triples",
    "length4",
    "length5",
    "renamed_unseen_pairs",
)
NON_SEEN_EXEC_SPLITS = (
    "unseen_pairs",
    "triples",
    "length4",
    "length5",
    "renamed_unseen_pairs",
)


def make_gen_train(seed: int) -> dict[str, Any]:
    """24 training programs x 24 distinct-token states = 576 (x, y, program) examples."""
    del seed  # deterministic by construction; seed kept for a uniform API
    X_blocks, Y_blocks, programs = [], [], []
    states = np.asarray(ALL_DISTINCT_STATES, dtype=np.int64)
    for p in TRAIN_PROGRAMS:
        X_blocks.append(states)
        Y_blocks.append(execute_program(p, states))
        programs.extend([p] * len(states))
    return _pack(programs, np.vstack(X_blocks), np.vstack(Y_blocks))


def train_permutations() -> set[tuple[int, ...]]:
    """Net permutations on distinct-token states realized by the 24 training programs."""
    x0 = np.asarray([0, 1, 2, 3], dtype=np.int64)
    return {tuple(int(v) for v in execute_program(p, x0)) for p in TRAIN_PROGRAMS}


def make_gen_unseen(seed: int) -> dict[str, Any]:
    """14 unseen net permutations x 24 distinct-token states = 336 generation tasks."""
    del seed
    p_train = train_permutations()
    all_perms = set(itertools.permutations(range(ALPHABET)))
    p_test = sorted(all_perms - p_train)
    states = np.asarray(ALL_DISTINCT_STATES, dtype=np.int64)
    X_blocks, Y_blocks = [], []
    for pi in p_test:
        idx = list(pi)
        X_blocks.append(states)
        Y_blocks.append(states[:, idx])
    X = np.vstack(X_blocks)
    Y = np.vstack(Y_blocks)
    # Padded program array is unused at test time; keep consistent schema with
    # PAD-only rows and zero lengths so evaluation helpers can share the loader.
    return {"X": X, "Y": Y, "programs": np.full((len(X), MAX_PROGRAM_LEN), PAD_OP, dtype=np.int64),
            "lengths": np.zeros(len(X), dtype=np.int64)}


def make_gen_renamed(seed: int) -> dict[str, Any]:
    """gen_unseen with one fixed token bijection per seed applied to x and y."""
    base = make_gen_unseen(seed)
    rho = np.random.default_rng(BASE_GEN_RENAMED + int(seed)).permutation(ALPHABET).astype(np.int64)
    return {
        "X": rho[base["X"]],
        "Y": rho[base["Y"]],
        "programs": base["programs"].copy(),
        "lengths": base["lengths"].copy(),
    }


def make_task_splits(seed: int) -> dict[str, Any]:
    """All splits for one seed (dev tuning or held-out evaluation)."""
    out: dict[str, Any] = {"exec_train": make_exec_train(seed), "gen_train": make_gen_train(seed)}
    for name in EXEC_SPLIT_NAMES:
        out[name] = make_exec_split(name, seed)
    out["gen_unseen"] = make_gen_unseen(seed)
    out["gen_renamed"] = make_gen_renamed(seed)
    return out


def raw_data_bytes(task: dict[str, Any]) -> int:
    """Raw task-array bytes (programs, lengths, X, Y), identical across models."""
    return int(sum(task[k].nbytes for k in ("programs", "lengths", "X", "Y")))


def program_valid(program: tuple[int, ...] | list[int], x: np.ndarray, y: np.ndarray) -> bool:
    """Validity: 1 <= len(program) <= 5 and oracle(program, x) == y."""
    if not (1 <= len(program) <= MAX_PROGRAM_LEN):
        return False
    return bool(np.array_equal(execute_program(program, x), y))
