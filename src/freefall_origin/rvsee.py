"""H05 RVSEE Stage 1 prototype: bit-packed role-filler retrieval.

Binary vector-symbolic pipeline:
    role/filler codes: random D-bit hypervectors stored bit-packed (uint64)
    bind: XOR (role XOR filler)
    bundle: bitwise majority over K bound pairs
    unbind: bundle XOR queried role
    cleanup: minimum Hamming distance over filler codebook

No parameters are fitted on training scenes; the codebook is the model.
This is a Stage 1 screening prototype (docs/STAGE1_PROTOCOL.md), not a
validated reasoning system.
"""
from __future__ import annotations

import numpy as np

DEFAULT_D = 512
DEFAULT_ROLES = 6
DEFAULT_FILLERS = 12
DEFAULT_K = 3

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _as_packed(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(np.ascontiguousarray(bits, dtype=np.uint8), axis=1)
    return np.ascontiguousarray(packed).view(np.uint64)


def make_codebooks(D: int, R: int, F: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (role_bits, filler_bits) uint8 codebooks generated from seed."""
    if D % 64 != 0:
        raise ValueError("D must be a multiple of 64 for uint64 bit packing")
    rng = np.random.default_rng(seed)
    role_bits = rng.integers(0, 2, size=(R, D), dtype=np.uint8)
    filler_bits = rng.integers(0, 2, size=(F, D), dtype=np.uint8)
    return role_bits, filler_bits


def _make_scenes(
    rng: np.random.Generator,
    role_packed: np.ndarray,
    filler_packed: np.ndarray,
    role_fillers: np.ndarray,
    n_scenes: int,
    K: int,
) -> dict[str, np.ndarray]:
    """Build scenes for a split. role_fillers: (R, n_options) filler indices."""
    R, F = role_packed.shape[0], filler_packed.shape[0]
    P = role_packed.shape[1]
    # K distinct roles per scene (uniform subset)
    roles = np.argsort(rng.random((n_scenes, R)), axis=1)[:, :K]
    qpos = rng.integers(0, K, size=n_scenes)
    rows = np.arange(n_scenes)
    query_roles = roles[rows, qpos]
    n_options = role_fillers.shape[1]
    choices = rng.integers(0, n_options, size=(n_scenes, K))
    fillers = np.empty((n_scenes, K), dtype=np.int64)
    for j in range(K):
        fillers[:, j] = role_fillers[roles[:, j], choices[:, j]]
    targets = fillers[rows, qpos]
    # XOR-bound packed vectors (n, K, P), then bitwise majority via bytes.
    bound = role_packed[roles] ^ filler_packed[fillers]
    bound_bits = np.unpackbits(
        np.ascontiguousarray(bound).view(np.uint8), axis=-1
    ).reshape(n_scenes, K, -1)
    bundle_bits = (bound_bits.sum(axis=1) >= (K // 2 + 1)).astype(np.uint8)
    bundle_packed = _as_packed(bundle_bits)
    X = np.empty((n_scenes, bundle_bits.shape[1] + R), dtype=np.float32)
    X[:, : bundle_bits.shape[1]] = bundle_bits.astype(np.float32) * 2.0 - 1.0
    role_oh = np.zeros((n_scenes, R), dtype=np.float32)
    role_oh[rows, query_roles] = 1.0
    X[:, bundle_bits.shape[1] :] = role_oh
    return {
        "X": X,
        "y": targets.astype(np.int64),
        "bundles_packed": bundle_packed,
        "query_roles": query_roles.astype(np.int64),
    }


def make_rvsee_task(
    seed: int,
    *,
    D: int = DEFAULT_D,
    R: int = DEFAULT_ROLES,
    F: int = DEFAULT_FILLERS,
    K: int = DEFAULT_K,
    n_train: int = 3000,
    n_test: int = 600,
) -> dict:
    """Create a fixed RVSEE task for a data seed.

    Seed formulas are fixed by the Stage 1 protocol:
      codebook seed = 9_050_000 + seed
      pair-split seed = 9_051_000 + seed
      train-scene seed = 9_052_000 + seed
      test-scene seed = 9_053_000 + seed
    """
    role_bits, filler_bits = make_codebooks(D, R, F, 9_050_000 + int(seed))
    role_packed = _as_packed(role_bits)
    filler_packed = _as_packed(filler_bits)
    split_rng = np.random.default_rng(9_051_000 + int(seed))
    n_train_per_role = F * 2 // 3  # 8 of 12
    role_train = np.empty((R, n_train_per_role), dtype=np.int64)
    role_test = np.empty((R, F - n_train_per_role), dtype=np.int64)
    for r in range(R):
        perm = split_rng.permutation(F)
        role_train[r] = perm[:n_train_per_role]
        role_test[r] = perm[n_train_per_role:]
    train = _make_scenes(
        np.random.default_rng(9_052_000 + int(seed)),
        role_packed, filler_packed, role_train, n_train, K,
    )
    test = _make_scenes(
        np.random.default_rng(9_053_000 + int(seed)),
        role_packed, filler_packed, role_test, n_test, K,
    )
    return {
        "seed": int(seed),
        "D": int(D), "R": int(R), "F": int(F), "K": int(K),
        "role_bits": role_bits,
        "filler_bits": filler_bits,
        "role_packed": role_packed,
        "filler_packed": filler_packed,
        "role_train_fillers": role_train,
        "role_test_fillers": role_test,
        "Xtr": train["X"], "ytr": train["y"],
        "Xte": test["X"], "yte": test["y"],
        "test_bundles_packed": test["bundles_packed"],
        "test_query_roles": test["query_roles"],
    }


def pack_codebook(role_bits: np.ndarray, filler_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack uint8 bit codebooks into the stored uint64 representation."""
    return _as_packed(role_bits), _as_packed(filler_bits)


def packed_hamming(unbound: np.ndarray, filler_packed: np.ndarray) -> np.ndarray:
    """Hamming distances (n_queries, n_fillers) between packed uint64 rows."""
    if hasattr(np, "bitwise_count"):
        out = np.empty((len(unbound), len(filler_packed)), dtype=np.int32)
        for j in range(len(filler_packed)):
            out[:, j] = np.bitwise_count(unbound ^ filler_packed[j]).sum(
                axis=1, dtype=np.int32
            )
        return out
    x = unbound[:, None, :] ^ filler_packed[None, :, :]
    b = np.ascontiguousarray(x).view(np.uint8)
    return _POPCOUNT[b].sum(axis=-1, dtype=np.int32)


def rvsee_predict(
    bundles_packed: np.ndarray,
    query_roles: np.ndarray,
    role_packed: np.ndarray,
    filler_packed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbind queried role and cleanup to nearest filler code.

    Returns (predicted filler indices, Hamming distances).
    """
    unbound = bundles_packed ^ role_packed[query_roles]
    dist = packed_hamming(unbound, filler_packed)
    return dist.argmin(axis=1).astype(np.int64), dist


def rvsee_model_bytes(role_packed: np.ndarray, filler_packed: np.ndarray) -> int:
    return int(role_packed.nbytes + filler_packed.nbytes)


def rvsee_param_words(role_packed: np.ndarray, filler_packed: np.ndarray) -> int:
    """Stored scalar words: packed uint64 codebook entries (not bits)."""
    return int(role_packed.size + filler_packed.size)
