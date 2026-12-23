"""GCPC v0.1: deterministic sparse routing/decision units for H13 Stage 1.

Protocol: docs/STAGE1_PROTOCOL_H13.md section 4. No gradients, no dense
matrix multiplication. Units are learned only from the training split; the
generation library is compiled at fit time from the learned units alone.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .ruleworld import (
    ALPHABET,
    ALL_DISTINCT_STATES,
    MAX_PROGRAM_LEN,
    NUM_OPS,
    PAD_OP,
    SEQ_LEN,
    TRAIN_PROGRAMS,
    apply_primitive,
    execute_program,
    program_valid,
    raw_data_bytes,
)

MDL_GAIN_MIN = 0.02
MIN_BRANCH_EXAMPLES = 4
MAX_DEPTH = 1

PERMS = tuple(sorted(itertools.permutations(range(ALPHABET))))
PERM_INDEX = {p: i for i, p in enumerate(PERMS)}
_CODE_TO_PERM_IDX = np.full(256, -1, dtype=np.int64)
for _i, _p in enumerate(PERMS):
    _CODE_TO_PERM_IDX[_p[0] * 64 + _p[1] * 16 + _p[2] * 4 + _p[3]] = _i
TRAIN_PROGRAM_SET = {tuple(int(x) for x in p) for p in TRAIN_PROGRAMS}


def identity_leaf() -> dict[str, Any]:
    return {"split": None, "root": (0, 1, 2, 3)}


def estimate_routing(X: np.ndarray, Y: np.ndarray) -> tuple[tuple[int, ...], int]:
    """Local fractional-vote routing table (protocol section 4.1).

    Returns ``(R, increments)`` where ``increments`` is the number of scalar
    vote increments (one per matched input index per output position/example).
    """
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    n = X.shape[0]
    votes = np.zeros((SEQ_LEN, ALPHABET), dtype=np.float64)
    increments = 0
    for u in range(SEQ_LEN):
        matches = X == Y[:, [u]]  # (n, 4) bool
        counts = matches.sum(axis=1)
        valid = counts > 0
        if np.any(valid):
            w = matches[valid].astype(np.float64) / counts[valid, None]
            votes[u] = w.sum(axis=0)
            increments += int(matches[valid].sum())
    routing = []
    for u in range(SEQ_LEN):
        if votes[u].max() > 0:
            routing.append(int(np.argmax(votes[u])))  # ties -> lowest index
        else:
            routing.append(int(u))  # identity row
    return tuple(routing), increments


def predict_leaf(routing: tuple[int, ...] | list[int], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.int64)
    return X[..., list(routing)]


def predict_unit(unit: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Apply one learned rule unit to a batch ``X`` of shape (N, 4)."""
    X = np.asarray(X, dtype=np.int64)
    if unit["split"] is None:
        return predict_leaf(unit["root"], X)
    i, j = unit["split"]
    eq = X[:, i] == X[:, j]
    out_eq = predict_leaf(unit["eq"], X)
    out_ne = predict_leaf(unit["ne"], X)
    return np.where(eq[:, None], out_eq, out_ne)


def _exact_match(pred: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.all(pred == Y, axis=1)


def fit_unit(X: np.ndarray, Y: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit one depth-1 routing/equality-split unit with fixed hyperparameters."""
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    n = X.shape[0]
    if n == 0:
        return identity_leaf(), {"singles": 0, "vote_increments": 0, "stored_entries": 4,
                                 "split": None, "empirical_error": 0.0}
    root, root_inc = estimate_routing(X, Y)
    root_pred = predict_leaf(root, X)
    root_err = float(np.mean(~_exact_match(root_pred, Y)))
    vote_increments = root_inc
    if root_err <= MDL_GAIN_MIN or MAX_DEPTH == 0:
        unit = {"split": None, "root": root}
        return unit, {
            "singles": int(n), "vote_increments": int(vote_increments),
            "stored_entries": 4, "split": None, "empirical_error": root_err,
        }
    best = None  # (err, (i,j), eq_routing, ne_routing)
    for i in range(SEQ_LEN):
        for j in range(i + 1, SEQ_LEN):
            eq_mask = X[:, i] == X[:, j]
            n_eq = int(eq_mask.sum())
            n_ne = n - n_eq
            if n_eq < MIN_BRANCH_EXAMPLES or n_ne < MIN_BRANCH_EXAMPLES:
                continue
            r_eq, inc_eq = estimate_routing(X[eq_mask], Y[eq_mask])
            r_ne, inc_ne = estimate_routing(X[~eq_mask], Y[~eq_mask])
            vote_increments += inc_eq + inc_ne
            pred = np.where(eq_mask[:, None], predict_leaf(r_eq, X), predict_leaf(r_ne, X))
            err = float(np.mean(~_exact_match(pred, Y)))
            if best is None or err < best[0] - 1e-12:
                best = (err, (i, j), r_eq, r_ne)
    if best is not None and (root_err - best[0]) >= MDL_GAIN_MIN - 1e-12:
        err, (i, j), r_eq, r_ne = best
        unit = {"split": (i, j), "eq": r_eq, "ne": r_ne}
        return unit, {
            "singles": int(n), "vote_increments": int(vote_increments),
            "stored_entries": 10, "split": [i, j], "empirical_error": err,
        }
    unit = {"split": None, "root": root}
    return unit, {
        "singles": int(n), "vote_increments": int(vote_increments),
        "stored_entries": 4, "split": None, "empirical_error": root_err,
    }


def _singles_mask(task: dict[str, Any]) -> np.ndarray:
    return task["lengths"] == 1


def fit_units_from_task(task: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit one unit per primitive from single-primitive examples in ``task``."""
    mask1 = _singles_mask(task)
    progs = task["programs"]
    X_all, Y_all = task["X"], task["Y"]
    units: list[dict[str, Any]] = []
    per_op: list[dict[str, Any]] = []
    total_votes = 0
    total_entries = 0
    for op in range(NUM_OPS):
        mask = mask1 & (progs[:, 0] == op)
        unit, info = fit_unit(X_all[mask], Y_all[mask])
        if int(mask.sum()) == 0:
            unit = identity_leaf()
            info["vote_increments"] = 0
            info["stored_entries"] = 4
        units.append(unit)
        per_op.append({"op": op, **info})
        total_votes += int(info["vote_increments"])
        total_entries += int(info["stored_entries"])
    return units, {
        "per_op": per_op, "vote_increments": int(total_votes),
        "stored_entries": int(total_entries),
        "singles_used": int(mask1.sum()),
    }


def fit_root_only_units(task: dict[str, Any]) -> list[dict[str, Any]]:
    """No-growth ablation: root routing table only, no equality splits."""
    mask1 = _singles_mask(task)
    units = []
    for op in range(NUM_OPS):
        mask = mask1 & (task["programs"][:, 0] == op)
        if int(mask.sum()) == 0:
            units.append(identity_leaf())
        else:
            root, _ = estimate_routing(task["X"][mask], task["Y"][mask])
            units.append({"split": None, "root": root})
    return units


def predict_exec(units: list[dict[str, Any]], task: dict[str, Any]) -> np.ndarray:
    """Composition controller: apply the learned units left-to-right."""
    X = np.asarray(task["X"], dtype=np.int64).copy()
    progs = task["programs"]
    lengths = task["lengths"]
    max_len = int(lengths.max()) if len(lengths) else 0
    for k in range(max_len):
        active = np.flatnonzero(lengths > k)
        if len(active) == 0:
            break
        ops = progs[active, k]
        for op in range(NUM_OPS):
            sel = active[ops == op]
            if len(sel):
                X[sel] = predict_unit(units[op], X[sel])
    return X


def exec_accuracy(pred: np.ndarray, Y: np.ndarray) -> float:
    return float(np.mean(_exact_match(pred, Y)))


def predict_only_first(units: list[dict[str, Any]], task: dict[str, Any]) -> np.ndarray:
    X = task["X"]
    ops = task["programs"][:, 0]
    out = np.empty_like(X)
    for op in range(NUM_OPS):
        sel = ops == op
        if np.any(sel):
            out[sel] = predict_unit(units[op], X[sel])
    return out


def _contains_op_mask(task: dict[str, Any], op: int) -> np.ndarray:
    slots = np.arange(task["programs"].shape[1])[None, :]
    valid = slots < task["lengths"][:, None]
    return np.any((task["programs"] == op) & valid, axis=1)


def _subset_task(task: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    return {
        "programs": task["programs"][mask],
        "lengths": task["lengths"][mask],
        "X": task["X"][mask],
        "Y": task["Y"][mask],
    }


def _concat_tasks(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        "programs": np.vstack([a["programs"], b["programs"]]),
        "lengths": np.concatenate([a["lengths"], b["lengths"]]),
        "X": np.vstack([a["X"], b["X"]]),
        "Y": np.vstack([a["Y"], b["Y"]]),
    }


def run_ablations(
    units: list[dict[str, Any]],
    train_task: dict[str, Any],
    unseen_pairs: dict[str, Any],
    triples: dict[str, Any],
) -> dict[str, Any]:
    """Pre-registered causal ablations (protocol section 4.5)."""
    full_unseen_acc = exec_accuracy(predict_exec(units, unseen_pairs), unseen_pairs["Y"])

    # Unit deletion on probes from unseen_pairs + triples containing primitive p.
    probes_all = _concat_tasks(unseen_pairs, triples)
    per_op = []
    for op in range(NUM_OPS):
        probe = _subset_task(probes_all, _contains_op_mask(probes_all, op))
        full_acc = exec_accuracy(predict_exec(units, probe), probe["Y"])
        ablated_units = list(units)
        ablated_units[op] = identity_leaf()
        abl_acc = exec_accuracy(predict_exec(ablated_units, probe), probe["Y"])
        per_op.append({
            "op": op, "n_probes": int(len(probe["X"])),
            "full_acc": full_acc, "ablated_acc": abl_acc, "drop": full_acc - abl_acc,
        })
    drops = [r["drop"] for r in per_op]
    unit_delete = {
        "per_op": per_op,
        "mean_drop": float(np.mean(drops)) if drops else 0.0,
        "n_ge_0.10": int(sum(d >= 0.10 - 1e-12 for d in drops)),
        "gate_mean_ge_0.20": bool(drops and float(np.mean(drops)) >= 0.20 - 1e-12),
        "gate_5of6_ge_0.10": bool(int(sum(d >= 0.10 - 1e-12 for d in drops)) >= 5),
    }
    unit_delete["gate_pass"] = bool(unit_delete["gate_mean_ge_0.20"] and unit_delete["gate_5of6_ge_0.10"])

    # No-growth: root leaves only (no equality splits), evaluated on unseen_pairs.
    root_units = fit_root_only_units(train_task)
    no_growth_acc = exec_accuracy(predict_exec(root_units, unseen_pairs), unseen_pairs["Y"])
    no_growth = {
        "full_acc": full_unseen_acc, "no_growth_acc": no_growth_acc,
        "drop": full_unseen_acc - no_growth_acc,
        "gate_drop_ge_0.10": bool((full_unseen_acc - no_growth_acc) >= 0.10 - 1e-12),
    }

    # Composition-off: apply only the first primitive unit on unseen pair programs.
    comp_off_acc = exec_accuracy(predict_only_first(units, unseen_pairs), unseen_pairs["Y"])
    comp_off = {
        "full_acc": full_unseen_acc, "composition_off_acc": comp_off_acc,
        "drop": full_unseen_acc - comp_off_acc,
        "gate_drop_ge_0.30": bool((full_unseen_acc - comp_off_acc) >= 0.30 - 1e-12),
    }
    return {
        "unit_deletion": unit_delete, "no_growth": no_growth,
        "composition_off": comp_off,
        "all_gates_pass": bool(unit_delete["gate_pass"] and no_growth["gate_drop_ge_0.10"]
                               and comp_off["gate_drop_ge_0.30"]),
    }


def fit_gcpc_gen(gen_train: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit generation units and compile the smallest-program library (fit time)."""
    units, unit_fit = fit_units_from_task(gen_train)
    states = np.asarray(ALL_DISTINCT_STATES, dtype=np.int64)
    library: dict[tuple[int, ...], tuple[int, ...]] = {}
    enumerated = 0
    for length in range(1, MAX_PROGRAM_LEN + 1):
        for prog in itertools.product(range(NUM_OPS), repeat=length):
            enumerated += 1
            cur = states
            for op in prog:
                cur = predict_unit(units[op], cur)
            key = tuple(int(v) for v in cur[0])
            if key not in library:
                library[key] = prog
    table = np.full((len(PERMS), MAX_PROGRAM_LEN), PAD_OP, dtype=np.uint8)
    lengths = np.zeros(len(PERMS), dtype=np.uint8)
    token_writes = 0
    for idx, pi in enumerate(PERMS):
        prog = library.get(pi)
        if prog is not None:
            lengths[idx] = len(prog)
            table[idx, : len(prog)] = prog
            token_writes += len(prog)
    model = {"units": units, "program_table": table, "program_lengths": lengths,
             "library_size": len(library)}
    compiled_entries = int(len(PERMS) * MAX_PROGRAM_LEN + len(PERMS))
    counts = {
        "unit_fit": unit_fit,
        "programs_enumerated": int(enumerated),
        "library_size": int(len(library)),
        "compiled_token_writes": int(token_writes + len(PERMS)),
        "compiled_library_entries": compiled_entries,
        "parameters": int(unit_fit["stored_entries"] + compiled_entries),
        "model_bytes": int(unit_fit["stored_entries"] + compiled_entries),
        "logical_forward_macs": 0.0,
        "logical_update_writes": int(
            unit_fit["vote_increments"] + unit_fit["stored_entries"] + token_writes + len(PERMS)
        ),
    }
    return model, counts


def _permutation_for_pair(x: np.ndarray, y: np.ndarray) -> tuple[int, ...]:
    # distinct-token rows only
    return tuple(int(np.flatnonzero(x == y[j])[0]) for j in range(SEQ_LEN))


def predict_gcpc_gen(model: dict[str, Any], X: np.ndarray, Y: np.ndarray) -> list[tuple[int, ...]]:
    """Test-time inference: lookup the compiled shortest program for each pair."""
    X = np.asarray(X, dtype=np.int64)
    Y = np.asarray(Y, dtype=np.int64)
    n = len(X)
    table = model["program_table"]
    lengths = model["program_lengths"]
    # Distinct-token rows: vectorised position-permutation lookup, then emit tuples.
    pi = np.empty((n, SEQ_LEN), dtype=np.int64)
    for j in range(SEQ_LEN):
        pi[:, j] = np.argmax(X == Y[:, [j]], axis=1)
    codes = pi[:, 0] * 64 + pi[:, 1] * 16 + pi[:, 2] * 4 + pi[:, 3]
    idxs = _CODE_TO_PERM_IDX[codes]
    chosen_len = lengths[idxs]
    chosen_table = table[idxs]
    return [tuple(int(v) for v in chosen_table[k, : int(chosen_len[k])]) for k in range(n)]


def oracle_shortest_programs() -> dict[tuple[int, ...], tuple[int, ...]]:
    """Diagnostic reference: oracle shortest program per distinct-token net permutation."""
    x0 = np.asarray([0, 1, 2, 3], dtype=np.int64)
    found: dict[tuple[int, ...], tuple[int, ...]] = {}
    for length in range(1, MAX_PROGRAM_LEN + 1):
        for prog in itertools.product(range(NUM_OPS), repeat=length):
            out = x0
            for op in prog:
                out = apply_primitive(op, out)
            key = tuple(int(v) for v in out)
            if key not in found:
                found[key] = prog
        if len(found) == len(PERMS):
            break
    return found


def eval_generation(
    programs_out: list[tuple[int, ...]],
    X: np.ndarray,
    Y: np.ndarray,
    shortest: dict[tuple[int, ...], tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    n = len(programs_out)
    valid = 0
    novel = 0
    exact_shortest = 0
    lengths = []
    for k, prog in enumerate(programs_out):
        lengths.append(len(prog))
        ok = program_valid(prog, X[k], Y[k])
        if ok:
            valid += 1
            if tuple(int(v) for v in prog) not in TRAIN_PROGRAM_SET:
                novel += 1
        if shortest is not None:
            pi = _permutation_for_pair(X[k], Y[k])
            if shortest.get(pi) == tuple(int(v) for v in prog):
                exact_shortest += 1
    return {
        "n": int(n),
        "validity_rate": float(valid / n) if n else 0.0,
        "novelty_rate": float(novel / n) if n else 0.0,
        "mean_generated_length": float(np.mean(lengths)) if lengths else 0.0,
        "exact_shortest_rate": float(exact_shortest / n) if (n and shortest is not None) else None,
        "n_valid": int(valid), "n_novel": int(novel),
    }


def exec_resource_counts(
    units: list[dict[str, Any]],
    unit_fit: dict[str, Any],
    train_task: dict[str, Any],
) -> dict[str, Any]:
    """Logical resource counts for the EXEC candidate (protocol section 7)."""
    return {
        "logical_forward_macs": 0.0,
        "logical_update_writes": int(unit_fit["vote_increments"] + unit_fit["stored_entries"]),
        "parameters": int(unit_fit["stored_entries"]),
        "model_bytes": int(unit_fit["stored_entries"]),
        "training_examples": int(len(train_task["X"])),
        "training_data_bytes": int(raw_data_bytes(train_task)),
    }


def gen_resource_counts(fit_counts: dict[str, Any], gen_train: dict[str, Any]) -> dict[str, Any]:
    return {
        "logical_forward_macs": 0.0,
        "logical_update_writes": int(fit_counts["logical_update_writes"]),
        "parameters": int(fit_counts["parameters"]),
        "model_bytes": int(fit_counts["model_bytes"]),
        "training_examples": int(len(gen_train["X"])),
        "training_data_bytes": int(raw_data_bytes(gen_train)),
    }
