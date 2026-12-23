"""CausalWorld task family for H14 LCC Stage 1.

Protocol: docs/STAGE1_PROTOCOL_H14.md (registered 2026-12-23, commit a01d290).
All shapes, seeds, splits, and RNG bases are fixed by the protocol.
"""
from __future__ import annotations

from typing import Any

import numpy as np

N_VARS = 5
N_STATES = 1 << N_VARS
N_TYPES = 8
TYPE_NAMES = ("root_low", "root_high", "copy", "not", "and", "or", "xor", "nand")
TYPE_ARITY = (0, 0, 1, 1, 2, 2, 2, 2)
NOISE = 0.05
N_TRAIN_GRAPHS = 48
N_OBS_SAMPLES = 4000
N_EVAL_GRAPHS = 32

SEEDS_DEV = [50, 51, 52]
SEEDS_HELD = [741, 742, 743, 744, 745]

# RNG bases fixed by the protocol (section 3.3).
BASE_TRAIN_GRAPHS = 9_200_000
BASE_TRAIN_SAMPLES = 9_201_000
BASE_UNSEEN_GRAPHS = 9_202_000
BASE_DEEP_CHAINS = 9_203_000
BASE_UNSEEN_QUERIES = 9_204_000
BASE_CONFOUNDED = 9_205_000
BASE_RENAMED_UNSEEN = 9_206_000
BASE_GEN_UNSEEN = 9_207_000
BASE_GEN_RENAMED = 9_208_000
BASE_GEN_SAMPLES = 9_300_000

EXEC_SPLIT_NAMES = [
    "seen_graphs", "unseen_graphs", "deep_chains",
    "unseen_queries", "confounded", "renamed_unseen",
]
GEN_SPLIT_NAMES = ["gen_unseen", "gen_renamed"]
ALL_SPLIT_NAMES = EXEC_SPLIT_NAMES + GEN_SPLIT_NAMES
NON_SEEN_EXEC_SPLITS = [
    "unseen_graphs", "deep_chains", "unseen_queries", "confounded", "renamed_unseen",
]

# STATE_BITS[s, i] = value of variable i in state s (bit i).
STATE_BITS = np.array(
    [[(s >> i) & 1 for i in range(N_VARS)] for s in range(N_STATES)],
    dtype=np.int8,
)
_BITS_EXT = np.concatenate(
    [STATE_BITS, np.zeros((N_STATES, 1), dtype=np.int8)], axis=1
)


def true_tables() -> np.ndarray:
    """True P(X=1 | type, parent configuration), padded to 4 columns.

    Parent config index is pc = 2*x_p0 + x_p1 with a dummy parent value 0:
    root -> pc=0; unary -> pc in {0,2}; binary -> pc in {0,1,2,3}.
    """
    T = np.zeros((N_TYPES, 4), dtype=np.float64)
    T[0, :] = 0.20
    T[1, :] = 0.80
    T[2, [0, 2]] = [NOISE, 1.0 - NOISE]          # copy
    T[3, [0, 2]] = [1.0 - NOISE, NOISE]          # not
    T[4, :] = [NOISE, NOISE, NOISE, 1.0 - NOISE]          # and
    T[5, :] = [NOISE, 1.0 - NOISE, 1.0 - NOISE, 1.0 - NOISE]  # or
    T[6, :] = [NOISE, 1.0 - NOISE, 1.0 - NOISE, NOISE]    # xor
    T[7, :] = [1.0 - NOISE, 1.0 - NOISE, 1.0 - NOISE, NOISE]  # nand
    return T


TRUE_TABLES = true_tables()


def adj_from_parents(parents: np.ndarray) -> np.ndarray:
    adj = np.zeros((N_VARS, N_VARS), dtype=np.int8)
    for i in range(N_VARS):
        for s in range(2):
            p = int(parents[i, s])
            if p < N_VARS:
                adj[i, p] = 1
    return adj


def scm_key(scm: dict[str, Any]) -> tuple:
    return (
        tuple((int(scm["parents"][i, 0]), int(scm["parents"][i, 1])) for i in range(N_VARS)),
        tuple(int(t) for t in scm["types"]),
    )


def _topo_depth(parents: np.ndarray, topo: list[int]) -> np.ndarray:
    depth = np.zeros(N_VARS, dtype=int)
    for node in topo:
        ps = [int(p) for p in parents[node] if int(p) < N_VARS]
        depth[node] = 0 if not ps else 1 + max(int(depth[p]) for p in ps)
    return depth


def sample_scm(rng: np.random.Generator, max_depth: int = 3) -> dict[str, Any]:
    while True:
        order = [int(x) for x in rng.permutation(N_VARS)]
        parents = np.full((N_VARS, 2), N_VARS, dtype=np.int64)
        types = np.zeros(N_VARS, dtype=np.int64)
        for k, node in enumerate(order):
            if k == 0:
                types[node] = int(rng.integers(0, 2))
                continue
            if k == 1:
                kind = 0 if rng.random() < (0.15 / 0.50) else 1
            else:
                r = rng.random()
                kind = 0 if r < 0.15 else (1 if r < 0.50 else 2)
            if kind == 0:
                types[node] = int(rng.integers(0, 2))
            elif kind == 1:
                p = order[int(rng.integers(0, k))]
                parents[node, 0] = p
                types[node] = 2 + int(rng.integers(0, 2))
            else:
                idx = rng.choice(k, size=2, replace=False)
                parents[node, 0] = order[int(idx[0])]
                parents[node, 1] = order[int(idx[1])]
                types[node] = 4 + int(rng.integers(0, 4))
        depth = _topo_depth(parents, order)
        if int(depth.max()) <= max_depth:
            return {
                "parents": parents,
                "types": types,
                "topo": order,
                "adj": adj_from_parents(parents),
            }


def sample_observational(scm: dict[str, Any], rng: np.random.Generator, m: int) -> np.ndarray:
    s = np.zeros((m, N_VARS), dtype=np.uint8)
    for node in scm["topo"]:
        p0 = int(scm["parents"][node, 0])
        p1 = int(scm["parents"][node, 1])
        left = s[:, p0] if p0 < N_VARS else 0
        right = s[:, p1] if p1 < N_VARS else 0
        pc = 2 * left + right
        p1v = TRUE_TABLES[int(scm["types"][node]), pc]
        s[:, node] = (rng.random(m) < p1v).astype(np.uint8)
    return s


def oracle_distributions(q_parents: np.ndarray, q_types: np.ndarray,
                         q_interventions: np.ndarray) -> np.ndarray:
    """Exact 32-state distributions under interventions (vectorized over queries)."""
    n_q = len(q_types)
    q = np.ones((n_q, N_STATES), dtype=np.float64)
    rows = np.arange(n_q)[:, None]
    bits = STATE_BITS
    for i in range(N_VARS):
        tq = TRUE_TABLES[q_types[:, i]]
        left = _BITS_EXT[:, q_parents[:, i, 0]].T
        right = _BITS_EXT[:, q_parents[:, i, 1]].T
        pc = 2 * left + right
        p1v = tq[rows, pc]
        b = bits[None, :, i]
        factor = np.where(b == 1, p1v, 1.0 - p1v)
        iv = q_interventions[:, i]
        mask = iv >= 0
        if np.any(mask):
            factor[mask] = (b == iv[mask, None]).astype(np.float64)
        q *= factor
    return q


def build_queries(scms: list[dict[str, Any]], specs: list[tuple[int, dict[int, int]]]) -> dict[str, Any]:
    n_q = len(specs)
    parents = np.zeros((n_q, N_VARS, 2), dtype=np.int64)
    types = np.zeros((n_q, N_VARS), dtype=np.int64)
    interventions = np.full((n_q, N_VARS), -1, dtype=np.int64)
    adj = np.zeros((n_q, N_VARS, N_VARS), dtype=np.int8)
    for q, (si, ivd) in enumerate(specs):
        scm = scms[si]
        parents[q] = scm["parents"]
        types[q] = scm["types"]
        adj[q] = scm["adj"]
        for v, val in ivd.items():
            interventions[q, int(v)] = int(val)
    type_onehot = np.zeros((n_q, N_VARS, N_TYPES), dtype=np.float32)
    query_onehot = np.zeros((n_q, N_VARS, 2), dtype=np.float32)
    for q in range(n_q):
        for i in range(N_VARS):
            type_onehot[q, i, int(types[q, i])] = 1.0
            iv = int(interventions[q, i])
            if iv >= 0:
                query_onehot[q, i, iv] = 1.0
    targets = oracle_distributions(parents, types, interventions)
    return {
        "parents": parents, "types": types, "interventions": interventions,
        "adj": adj, "type_onehot": type_onehot, "query_onehot": query_onehot,
        "targets": targets, "n_queries": n_q,
    }


def single_specs(n_scms: int) -> list[tuple[int, dict[int, int]]]:
    return [
        (si, {j: v})
        for si in range(n_scms) for j in range(N_VARS) for v in (0, 1)
    ]


def make_train_scms(seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(BASE_TRAIN_GRAPHS + int(seed))
    scms: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    while len(scms) < N_TRAIN_GRAPHS:
        scm = sample_scm(rng, max_depth=3)
        key = scm_key(scm)
        if key in seen:
            continue
        seen.add(key)
        scms.append(scm)
    return scms


def make_train(seed: int) -> dict[str, Any]:
    scms = make_train_scms(seed)
    rng_s = np.random.default_rng(BASE_TRAIN_SAMPLES + int(seed))
    samples = np.stack([sample_observational(scm, rng_s, N_OBS_SAMPLES) for scm in scms], axis=0)
    queries = build_queries(scms, single_specs(len(scms)))
    scm_parents = np.stack([s["parents"] for s in scms], axis=0)
    scm_types = np.stack([s["types"] for s in scms], axis=0)
    return {
        "name": "train", "scms": scms, "samples": samples,
        "scm_parents": scm_parents, "scm_types": scm_types,
        "queries": queries, "n_train_graphs": len(scms),
    }


def _fresh_scms(rng: np.random.Generator, n: int, train_keys: set[tuple],
                max_depth: int = 3) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 20000:
            raise RuntimeError("could not sample enough fresh SCMs")
        scm = sample_scm(rng, max_depth=max_depth)
        key = scm_key(scm)
        if key in train_keys or key in seen:
            continue
        seen.add(key)
        out.append(scm)
    return out


def _chain_scm(rng: np.random.Generator, topo: list[int]) -> dict[str, Any]:
    parents = np.full((N_VARS, 2), N_VARS, dtype=np.int64)
    types = np.zeros(N_VARS, dtype=np.int64)
    types[topo[0]] = int(rng.integers(0, 2))
    for k in range(1, N_VARS):
        node, parent = topo[k], topo[k - 1]
        parents[node, 0] = parent
        types[node] = 2 + int(rng.integers(0, 2))
    return {"parents": parents, "types": types, "topo": list(topo),
            "adj": adj_from_parents(parents)}


def _relabel(scm: dict[str, Any], rho: np.ndarray) -> dict[str, Any]:
    parents = np.full((N_VARS, 2), N_VARS, dtype=np.int64)
    types = np.zeros(N_VARS, dtype=np.int64)
    for old in range(N_VARS):
        new = int(rho[old])
        types[new] = scm["types"][old]
        for s in range(2):
            p = int(scm["parents"][old, s])
            parents[new, s] = N_VARS if p == N_VARS else int(rho[p])
    return {
        "parents": parents, "types": types,
        "topo": [int(rho[o]) for o in scm["topo"]],
        "adj": adj_from_parents(parents),
    }


def _task_from_queries(name: str, queries: dict[str, Any], n_graphs: int | None = None) -> dict[str, Any]:
    out = dict(queries)
    out["name"] = name
    if n_graphs is not None:
        out["n_graphs"] = int(n_graphs)
    return out


def make_eval_split(name: str, seed: int, train_task: dict[str, Any] | None = None,
                    n_graphs: int = N_EVAL_GRAPHS) -> dict[str, Any]:
    """Construct an EXEC or GEN evaluation split from protocol spec."""
    if name == "seen_graphs":
        tr = train_task if train_task is not None else make_train(seed)
        return _task_from_queries(name, tr["queries"], tr["n_train_graphs"])
    if name not in ALL_SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}")

    if train_task is not None:
        train_keys = {scm_key(s) for s in train_task["scms"]}
    else:
        train_keys = {scm_key(s) for s in make_train_scms(seed)}

    if name == "unseen_graphs":
        rng = np.random.default_rng(BASE_UNSEEN_GRAPHS + int(seed))
        scms = _fresh_scms(rng, n_graphs, train_keys)
        return _task_from_queries(name, build_queries(scms, single_specs(n_graphs)), n_graphs)

    if name == "deep_chains":
        rng = np.random.default_rng(BASE_DEEP_CHAINS + int(seed))
        scms = []
        seen: set[tuple] = set()
        while len(scms) < n_graphs:
            topo = [int(x) for x in rng.permutation(N_VARS)]
            scm = _chain_scm(rng, topo)
            key = scm_key(scm)
            if key in train_keys or key in seen:
                continue
            seen.add(key)
            scms.append(scm)
        return _task_from_queries(name, build_queries(scms, single_specs(n_graphs)), n_graphs)

    if name == "unseen_queries":
        rng = np.random.default_rng(BASE_UNSEEN_QUERIES + int(seed))
        scms = _fresh_scms(rng, n_graphs, train_keys)
        specs: list[tuple[int, dict[int, int]]] = []
        all_combos = [
            (i, j, a, b)
            for i in range(N_VARS) for j in range(i + 1, N_VARS)
            for a in (0, 1) for b in (0, 1)
        ]
        for si in range(n_graphs):
            order = rng.permutation(len(all_combos))[:20]
            for idx in order:
                i, j, a, b = all_combos[int(idx)]
                specs.append((si, {i: a, j: b}))
        return _task_from_queries(name, build_queries(scms, specs), n_graphs)

    if name == "confounded":
        rng = np.random.default_rng(BASE_CONFOUNDED + int(seed))
        selected: list[dict[str, Any]] = []
        seen: set[tuple] = set()
        attempts = 0
        while len(selected) < n_graphs:
            attempts += 1
            if attempts > 8000:
                raise RuntimeError("could not sample enough confounded graphs")
            scm = sample_scm(rng, max_depth=3)
            key = scm_key(scm)
            if key in train_keys or key in seen:
                continue
            single = single_specs(1)
            q = build_queries([scm], single)
            obs = oracle_distributions(
                q["parents"][:1], q["types"][:1], np.full((1, N_VARS), -1, dtype=np.int64)
            )[0]
            gap_ok = False
            for qi, (_, ivd) in enumerate(single):
                (j, v), = ivd.items()
                denom = float(obs[STATE_BITS[:, j] == v].sum())
                if denom <= 1e-12:
                    continue
                p_int = q["targets"][qi]
                for y in range(N_VARS):
                    if y == j:
                        continue
                    p_obs_y = float(obs[(STATE_BITS[:, j] == v) & (STATE_BITS[:, y] == 1)].sum() / denom)
                    p_do_y = float(p_int[STATE_BITS[:, y] == 1].sum())
                    if abs(p_obs_y - p_do_y) >= 0.20:
                        gap_ok = True
                        break
                if gap_ok:
                    break
            if gap_ok:
                seen.add(key)
                selected.append(scm)
        return _task_from_queries(name, build_queries(selected, single_specs(n_graphs)), n_graphs)

    if name in ("renamed_unseen", "gen_renamed"):
        base = BASE_RENAMED_UNSEEN if name == "renamed_unseen" else BASE_GEN_RENAMED
        rng = np.random.default_rng(base + int(seed))
        scms = _fresh_scms(rng, n_graphs, train_keys)
        relabeled = []
        for scm in scms:
            rho = rng.permutation(N_VARS)
            relabeled.append(_relabel(scm, rho))
        return _task_from_queries(name, build_queries(relabeled, single_specs(n_graphs)), n_graphs)

    # gen_unseen
    rng = np.random.default_rng(BASE_GEN_UNSEEN + int(seed))
    scms = _fresh_scms(rng, n_graphs, train_keys)
    return _task_from_queries(name, build_queries(scms, single_specs(n_graphs)), n_graphs)


def feature_flat(task: dict[str, Any]) -> np.ndarray:
    """75-dim baseline input: adj 25 + type one-hot 40 + query one-hot 10."""
    q = task["n_queries"]
    return np.concatenate([
        task["adj"].reshape(q, N_VARS * N_VARS).astype(np.float32),
        task["type_onehot"].reshape(q, N_VARS * N_TYPES).astype(np.float32),
        task["query_onehot"].reshape(q, N_VARS * 2).astype(np.float32),
    ], axis=1)


def feature_seq(task: dict[str, Any]) -> np.ndarray:
    """6 x 13 tokens: 5 node tokens (adj row 5 + type one-hot 8) + query token."""
    q = task["n_queries"]
    nodes = np.concatenate([
        task["adj"].astype(np.float32),
        task["type_onehot"].astype(np.float32),
    ], axis=2)  # (Q,5,13)
    q_tok = np.concatenate([
        task["query_onehot"].reshape(q, N_VARS * 2).astype(np.float32),
        np.zeros((q, 3), dtype=np.float32),
    ], axis=1)[:, None, :]  # (Q,1,13)
    return np.concatenate([nodes, q_tok], axis=1)


def raw_data_bytes(task: dict[str, Any], include_targets: bool = True) -> int:
    total = int(task["adj"].nbytes) + int(task["type_onehot"].nbytes) + int(task["query_onehot"].nbytes)
    if include_targets:
        total += int(task["targets"].nbytes)
    return total
