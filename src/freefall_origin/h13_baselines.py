"""Memorizer and tuned dense neural baselines for H13 RuleWorld Stage 1.

Protocol: docs/STAGE1_PROTOCOL_H13.md sections 5-7.
All neural fits are CPU-only PyTorch, batch size 64, Adam, cross-entropy,
2 threads; init/shuffle seeded with 9_150_000 + run seed. Prediction helpers
accept raw task dicts and include preprocessing (one-hot/tokenisation).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .ruleworld import ALPHABET, MAX_PROGRAM_LEN, NUM_OPS, PAD_OP, SEQ_LEN, raw_data_bytes

DENSE_BATCH = 64
DENSE_THREADS = 2
TORCH_SEED_BASE = 9_150_000
EXEC_VOCAB = 12  # ops 0-5, SEP=6, state tokens 7-10, PAD=11
EXEC_PAD = 11
EXEC_SEP = 6
GEN_SEP = 6
GEN_EOS = 11
GEN_BOS = 12
GEN_PAD = 13
GEN_VOCAB = 14


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(DENSE_THREADS)
    return torch, nn, F


def _seed_torch(seed: int):
    torch, _, _ = _torch()
    torch.manual_seed(TORCH_SEED_BASE + int(seed))
    return torch


def _mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


# ---------------------------------------------------------------------------
# Memorizers (EXEC)
# ---------------------------------------------------------------------------


def _program_tuples(task: dict[str, Any]) -> list[tuple[int, ...]]:
    progs = task["programs"]
    lengths = task["lengths"]
    return [tuple(int(v) for v in progs[i, : int(lengths[i])]) for i in range(len(lengths))]


class ExecLookupExact:
    def fit(self, task: dict[str, Any]) -> "ExecLookupExact":
        self.table: dict[tuple, tuple] = {}
        progs = task["programs"]
        lengths = task["lengths"]
        X, Y = task["X"], task["Y"]
        for i in range(len(X)):
            p = tuple(int(v) for v in progs[i, : int(lengths[i])])
            self.table[(p, tuple(int(v) for v in X[i]))] = tuple(int(v) for v in Y[i])
        counts: dict[tuple, int] = {}
        for i in range(len(Y)):
            key = tuple(int(v) for v in Y[i])
            counts[key] = counts.get(key, 0) + 1
        best_n = max(counts.values())
        self.fallback = min(k for k, v in counts.items() if v == best_n)
        return self

    def predict(self, task: dict[str, Any]) -> np.ndarray:
        progs = task["programs"]
        lengths = task["lengths"]
        X = task["X"]
        out = np.empty_like(X)
        for i in range(len(X)):
            p = tuple(int(v) for v in progs[i, : int(lengths[i])])
            key = (p, tuple(int(v) for v in X[i]))
            out[i] = self.table.get(key, self.fallback)
        return out


def _exec_onehot_features(task: dict[str, Any]) -> np.ndarray:
    progs = task["programs"]
    onehot_p = np.eye(7, dtype=np.float32)[progs].reshape(len(progs), -1)
    onehot_x = np.eye(4, dtype=np.float32)[task["X"]].reshape(len(progs), -1)
    return np.concatenate([onehot_p, onehot_x], axis=1)


class ExecKNN1:
    def fit(self, task: dict[str, Any]) -> "ExecKNN1":
        self.train_feat = _exec_onehot_features(task)
        self.train_Y = np.asarray(task["Y"], dtype=np.int64).copy()
        return self

    def predict(self, task: dict[str, Any]) -> np.ndarray:
        test_feat = _exec_onehot_features(task)
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b ; squared distances keep ordering
        d2 = (
            np.sum(test_feat**2, axis=1)[:, None]
            + np.sum(self.train_feat**2, axis=1)[None, :]
            - 2.0 * test_feat @ self.train_feat.T
        )
        idx = np.argmin(d2, axis=1)  # ties -> first training example (np.argmin)
        return self.train_Y[idx]


# ---------------------------------------------------------------------------
# Memorizers (GEN)
# ---------------------------------------------------------------------------


class GenLookup:
    def fit(self, gen_train: dict[str, Any]) -> "GenLookup":
        progs = _program_tuples(gen_train)
        X, Y = gen_train["X"], gen_train["Y"]
        self.table: dict[tuple, tuple[int, ...]] = {}
        for i in range(len(X)):
            key = (tuple(int(v) for v in X[i]), tuple(int(v) for v in Y[i]))
            if key not in self.table:
                self.table[key] = progs[i]
        counts: dict[tuple[int, ...], int] = {}
        for p in progs:
            counts[p] = counts.get(p, 0) + 1
        best_n = max(counts.values())
        self.fallback = min(k for k, v in counts.items() if v == best_n)
        return self

    def predict(self, task: dict[str, Any]) -> list[tuple[int, ...]]:
        X, Y = task["X"], task["Y"]
        out = []
        for i in range(len(X)):
            key = (tuple(int(v) for v in X[i]), tuple(int(v) for v in Y[i]))
            out.append(self.table.get(key, self.fallback))
        return out


class GenKNN:
    def fit(self, gen_train: dict[str, Any]) -> "GenKNN":
        X = np.eye(ALPHABET, dtype=np.float32)[gen_train["X"]].reshape(len(gen_train["X"]), -1)
        Y = np.eye(ALPHABET, dtype=np.float32)[gen_train["Y"]].reshape(len(gen_train["Y"]), -1)
        self.train_feat = np.concatenate([X, Y], axis=1)
        self.train_progs = _program_tuples(gen_train)
        return self

    def predict(self, task: dict[str, Any]) -> list[tuple[int, ...]]:
        X = np.eye(ALPHABET, dtype=np.float32)[task["X"]].reshape(len(task["X"]), -1)
        Y = np.eye(ALPHABET, dtype=np.float32)[task["Y"]].reshape(len(task["Y"]), -1)
        test_feat = np.concatenate([X, Y], axis=1)
        d2 = (
            np.sum(test_feat**2, axis=1)[:, None]
            + np.sum(self.train_feat**2, axis=1)[None, :]
            - 2.0 * test_feat @ self.train_feat.T
        )
        idx = np.argmin(d2, axis=1)
        return [self.train_progs[int(i)] for i in idx]


# ---------------------------------------------------------------------------
# Dense EXEC baselines (PyTorch)
# ---------------------------------------------------------------------------


def _encode_exec(task: dict[str, Any]):
    progs = task["programs"]
    X = task["X"]
    lengths = task["lengths"]
    n = len(X)
    feat = np.concatenate(
        [
            np.eye(7, dtype=np.float32)[progs].reshape(n, -1),
            np.eye(4, dtype=np.float32)[X].reshape(n, -1),
        ],
        axis=1,
    )
    max_t = MAX_PROGRAM_LEN + 1 + SEQ_LEN  # 10
    ids = np.full((n, max_t), EXEC_PAD, dtype=np.int64)
    rows = np.arange(n)
    for k in range(MAX_PROGRAM_LEN):
        sel = lengths > k
        ids[rows[sel], k] = progs[sel, k]
    ids[rows, lengths] = EXEC_SEP
    for k in range(SEQ_LEN):
        ids[rows, lengths + 1 + k] = X[:, k] + (NUM_OPS + 1)  # tokens 7-10
    seq_lens = lengths + 1 + SEQ_LEN
    return feat, ids, seq_lens.astype(np.int64)


def _exec_ce_np(logits: np.ndarray, Y: np.ndarray) -> float:
    z = logits - logits.max(axis=-1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=-1))
    target = np.take_along_axis(z, Y[..., None], axis=-1)[..., 0]
    return float(np.mean(lse - target))


def predict_exec_logits(kind: str, model: Any, task: dict[str, Any]) -> np.ndarray:
    torch, _, _ = _torch()
    feat, ids, seq_lens = _encode_exec(task)
    model.eval()
    with torch.no_grad():
        if kind == "dense_mlp":
            out = model(torch.from_numpy(feat))
        else:
            out = model(torch.from_numpy(ids), torch.from_numpy(seq_lens))
    return out.cpu().numpy()


def exec_metrics_from_logits(logits: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    pred = logits.argmax(axis=-1)
    return {
        "exact_acc": float(np.mean(np.all(pred == Y, axis=1))),
        "per_token_acc": float(np.mean(pred == Y)),
        "ce": _exec_ce_np(logits, Y),
    }


def _fit_exec_neural(kind: str, train_task: dict[str, Any], cfg: dict[str, Any], seed: int):
    torch, nn, F = _torch()
    _seed_torch(seed)
    feat, ids, seq_lens = _encode_exec(train_task)
    Y = torch.from_numpy(np.asarray(train_task["Y"], dtype=np.int64))
    n = len(Y)
    if kind == "dense_mlp":
        hidden = int(cfg["hidden"])

        class ExecMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(51, hidden), nn.ReLU(), nn.Linear(hidden, 16)
                )

            def forward(self, x):
                return self.net(x).view(-1, SEQ_LEN, ALPHABET)

        model = ExecMLP()
        x_tensor = torch.from_numpy(feat)

        def forward_fn(idx):
            return model(x_tensor[idx])

    elif kind == "dense_gru":
        hidden = int(cfg["hidden"])

        class ExecGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(EXEC_VOCAB, 16)
                self.gru = nn.GRU(16, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 16)

            def forward(self, ids_b, lens_b):
                e = self.emb(ids_b)
                out, _ = self.gru(e)
                last_idx = (lens_b - 1).long()
                gathered = out[torch.arange(out.shape[0]), last_idx]
                return self.head(gathered).view(-1, SEQ_LEN, ALPHABET)

        model = ExecGRU()
        ids_t = torch.from_numpy(ids)
        lens_t = torch.from_numpy(seq_lens)

        def forward_fn(idx):
            return model(ids_t[idx], lens_t[idx])

    elif kind == "tiny_transformer":
        d_model = int(cfg["d_model"])

        class ExecTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(EXEC_VOCAB, d_model)
                self.pos = nn.Embedding(12, d_model)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=2, dim_feedforward=2 * d_model,
                    dropout=0.0, batch_first=True,
                )
                self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
                self.head = nn.Linear(d_model, 16)

            def forward(self, ids_b, lens_b):
                B, T = ids_b.shape
                positions = torch.arange(T, device=ids_b.device)
                x = self.emb(ids_b) + self.pos(positions)[None, :, :]
                pad_mask = ids_b == EXEC_PAD
                h = self.enc(x, src_key_padding_mask=pad_mask)
                valid = (torch.arange(T, device=ids_b.device)[None, :] < lens_b[:, None]).float()
                pooled = (h * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
                return self.head(pooled).view(-1, SEQ_LEN, ALPHABET)

        model = ExecTransformer()
        ids_t = torch.from_numpy(ids)
        lens_t = torch.from_numpy(seq_lens)

        def forward_fn(idx):
            return model(ids_t[idx], lens_t[idx])
    else:
        raise ValueError(kind)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    gen = torch.Generator().manual_seed(TORCH_SEED_BASE + int(seed))
    steps = 0
    model.train()
    for _ in range(int(cfg["epochs"])):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, DENSE_BATCH):
            idx = perm[start:start + DENSE_BATCH]
            opt.zero_grad(set_to_none=True)
            logits = forward_fn(idx)
            loss = F.cross_entropy(logits.reshape(-1, ALPHABET), Y[idx].reshape(-1))
            loss.backward()
            opt.step()
            steps += 1
    params = int(sum(p.numel() for p in model.parameters()))
    info = {
        "kind": kind, **{k: cfg[k] for k in cfg}, "seed": int(seed),
        "params": params, "steps": int(steps), "batch_size": DENSE_BATCH,
    }
    return model, info


def fit_exec_baseline(kind: str, train_task: dict[str, Any], cfg: dict[str, Any], seed: int):
    if kind == "dense_mlp":
        return _fit_exec_neural("dense_mlp", train_task, cfg, seed)
    if kind == "dense_gru":
        return _fit_exec_neural("dense_gru", train_task, cfg, seed)
    if kind == "tiny_transformer":
        return _fit_exec_neural("tiny_transformer", train_task, cfg, seed)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Dense GEN baselines (PyTorch)
# ---------------------------------------------------------------------------


def _gen_targets_mlp(gen_train: dict[str, Any]) -> np.ndarray:
    n = len(gen_train["X"])
    target = np.full((n, MAX_PROGRAM_LEN), 7, dtype=np.int64)  # PAD class 7
    progs, lengths = gen_train["programs"], gen_train["lengths"]
    for i in range(n):
        L = int(lengths[i])
        target[i, :L] = progs[i, :L]
        if L < MAX_PROGRAM_LEN:
            target[i, L] = 6  # EOS class 6
    return target


def _gen_xy_onehot(task: dict[str, Any]) -> np.ndarray:
    x = np.eye(ALPHABET, dtype=np.float32)[task["X"]].reshape(len(task["X"]), -1)
    y = np.eye(ALPHABET, dtype=np.float32)[task["Y"]].reshape(len(task["Y"]), -1)
    return np.concatenate([x, y], axis=1)


def _gen_encoder_ids(task: dict[str, Any]) -> np.ndarray:
    n = len(task["X"])
    ids = np.empty((n, 2 * SEQ_LEN + 1), dtype=np.int64)
    ids[:, :SEQ_LEN] = task["X"] + (NUM_OPS + 1)
    ids[:, SEQ_LEN] = GEN_SEP
    ids[:, SEQ_LEN + 1:] = task["Y"] + (NUM_OPS + 1)
    return ids


def _gen_gru_targets(gen_train: dict[str, Any]):
    n = len(gen_train["X"])
    lengths = gen_train["lengths"]
    progs = gen_train["programs"]
    max_t = int(lengths.max()) + 1  # ops + EOS
    dec_in = np.full((n, max_t), GEN_PAD, dtype=np.int64)
    target = np.full((n, max_t), GEN_PAD, dtype=np.int64)
    for i in range(n):
        L = int(lengths[i])
        dec_in[i, 0] = GEN_BOS
        dec_in[i, 1:L + 1] = progs[i, :L]
        target[i, :L] = progs[i, :L]
        target[i, L] = GEN_EOS
    return dec_in, target


def _perm_for_pair(x: np.ndarray, y: np.ndarray) -> tuple[int, ...]:
    return tuple(int(np.flatnonzero(x == y[j])[0]) for j in range(SEQ_LEN))


def gen_reference_ce(
    kind: str,
    model: Any,
    task: dict[str, Any],
    shortest: dict[tuple[int, ...], tuple[int, ...]],
) -> float:
    """Teacher-forced CE of the oracle-shortest reference program (dev tie-break / diagnostic).

    gen_unseen/gen_renamed tasks do not carry a target program; the canonical
    reference is the lexicographically first shortest oracle program (<=5 ops).
    """
    torch, _, F = _torch()
    refs = [_perm_for_pair(task["X"][i], task["Y"][i]) for i in range(len(task["X"]))]
    ref_progs = [shortest[pi] for pi in refs]
    n = len(ref_progs)
    model.eval()
    with torch.no_grad():
        if kind == "gen_mlp":
            logits = model(torch.from_numpy(_gen_xy_onehot(task)))  # (N,5,8)
            total = torch.zeros((), dtype=torch.float32)
            count = 0
            for i, ref in enumerate(ref_progs):
                L = len(ref)
                slots = list(ref) + [6]  # ops then EOS
                for s, tgt in enumerate(slots):
                    if s >= MAX_PROGRAM_LEN:
                        continue
                    total = total + F.cross_entropy(logits[i, s].unsqueeze(0), torch.tensor([tgt]))
                    count += 1
            return float((total / max(count, 1)).item())
        if kind == "gen_gru":
            max_t = max(len(p) for p in ref_progs) + 1
            dec_in = np.full((n, max_t), GEN_PAD, dtype=np.int64)
            tgt = np.full((n, max_t), GEN_PAD, dtype=np.int64)
            for i, ref in enumerate(ref_progs):
                L = len(ref)
                dec_in[i, 0] = GEN_BOS
                dec_in[i, 1:L + 1] = ref
                tgt[i, :L] = ref
                tgt[i, L] = GEN_EOS
            enc_ids = torch.from_numpy(_gen_encoder_ids(task))
            _, h = model.enc(model.emb(enc_ids))
            out, _ = model.dec(model.emb(torch.from_numpy(dec_in)), h)
            logits = model.head(out)
            loss = F.cross_entropy(
                logits.reshape(-1, GEN_VOCAB), torch.from_numpy(tgt).reshape(-1),
                ignore_index=GEN_PAD,
            )
            return float(loss.item())
        if kind == "gen_transformer":
            seq = np.full((n, 16), GEN_PAD, dtype=np.int64)
            seq[:, 0] = GEN_BOS
            seq[:, 1:5] = task["X"] + (NUM_OPS + 1)
            seq[:, 5] = GEN_SEP
            seq[:, 6:10] = task["Y"] + (NUM_OPS + 1)
            seq[:, 10] = GEN_SEP
            for i, ref in enumerate(ref_progs):
                L = len(ref)
                seq[i, 11:11 + L] = ref
                seq[i, 11 + L] = GEN_EOS
            logits = model(torch.from_numpy(seq))
            total = torch.zeros((), dtype=torch.float32)
            count = 0
            for i, ref in enumerate(ref_progs):
                L = len(ref)
                for s, tgt in enumerate(list(ref) + [GEN_EOS]):
                    total = total + F.cross_entropy(
                        logits[i, 10 + s].unsqueeze(0), torch.tensor([tgt])
                    )
                    count += 1
            return float((total / max(count, 1)).item())
    raise ValueError(kind)


def _gen_transformer_seq(gen_train: dict[str, Any], max_len: int = 16) -> np.ndarray:
    n = len(gen_train["X"])
    seq = np.full((n, max_len), GEN_PAD, dtype=np.int64)
    X, Y = gen_train["X"], gen_train["Y"]
    progs, lengths = gen_train["programs"], gen_train["lengths"]
    seq[:, 0] = GEN_BOS
    seq[:, 1:5] = X + (NUM_OPS + 1)
    seq[:, 5] = GEN_SEP
    seq[:, 6:10] = Y + (NUM_OPS + 1)
    seq[:, 10] = GEN_SEP
    for i in range(n):
        L = int(lengths[i])
        seq[i, 11:11 + L] = progs[i, :L]
        seq[i, 11 + L] = GEN_EOS
    return seq


def _attention_allowed(torch, logits):
    # vocabulary restriction for GRU/Transformer: ops 0-5 or EOS=11
    allowed_ids = [0, 1, 2, 3, 4, 5, GEN_EOS]
    return logits[:, allowed_ids]


def _pick_allowed_token(torch, logits):
    sub = _attention_allowed(torch, logits)
    choice = sub.argmax(dim=-1)
    tok = torch.where(choice == 6, torch.full_like(choice, GEN_EOS), choice)
    return tok


def _decode_gen_mlp(model: Any, task: dict[str, Any]) -> list[tuple[int, ...]]:
    torch, _, _ = _torch()
    feat = _gen_xy_onehot(task)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(feat)).cpu().numpy()  # (N,5,8)
    out = []
    for i in range(len(feat)):
        seq = []
        for slot in range(MAX_PROGRAM_LEN):
            cls = int(np.argmax(logits[i, slot]))
            if cls == 6 or cls == 7:  # EOS or PAD terminates emission
                break
            seq.append(cls)
        out.append(tuple(seq))
    return out


def _decode_gen_gru(model: Any, task: dict[str, Any]) -> list[tuple[int, ...]]:
    torch, _, _ = _torch()
    enc_ids = torch.from_numpy(_gen_encoder_ids(task))
    n = len(enc_ids)
    model.eval()
    seqs: list[list[int]] = [[] for _ in range(n)]
    active = np.ones(n, dtype=bool)
    with torch.no_grad():
        _, h = model.enc(model.emb(enc_ids))
        inp = torch.full((n, 1), GEN_BOS, dtype=torch.long)
        for _ in range(MAX_PROGRAM_LEN):
            out, h = model.dec(model.emb(inp), h)
            logits = model.head(out[:, -1, :])
            tok = _pick_allowed_token(torch, logits).cpu().numpy()
            for i in range(n):
                if active[i]:
                    if int(tok[i]) == GEN_EOS:
                        active[i] = False
                    else:
                        seqs[i].append(int(tok[i]))
            inp = torch.from_numpy(tok.astype(np.int64)).view(n, 1)
            if not np.any(active):
                break
    return [tuple(s) for s in seqs]


def _decode_gen_transformer(model: Any, task: dict[str, Any]) -> list[tuple[int, ...]]:
    torch, _, _ = _torch()
    n = len(task["X"])
    base = np.full((n, 11), GEN_PAD, dtype=np.int64)
    base[:, 0] = GEN_BOS
    base[:, 1:5] = task["X"] + (NUM_OPS + 1)
    base[:, 5] = GEN_SEP
    base[:, 6:10] = task["Y"] + (NUM_OPS + 1)
    base[:, 10] = GEN_SEP
    seqs: list[list[int]] = [[] for _ in range(n)]
    active = np.ones(n, dtype=bool)
    seq = base
    model.eval()
    with torch.no_grad():
        for _ in range(MAX_PROGRAM_LEN):
            logits = model(torch.from_numpy(seq))
            last = logits[:, -1, :]
            tok = _pick_allowed_token(torch, last).cpu().numpy()
            for i in range(n):
                if active[i]:
                    if int(tok[i]) == GEN_EOS:
                        active[i] = False
                    else:
                        seqs[i].append(int(tok[i]))
            seq = np.concatenate([seq, tok.astype(np.int64)[:, None]], axis=1)
            if not np.any(active):
                break
    return [tuple(s) for s in seqs]


def predict_gen_programs(kind: str, model: Any, task: dict[str, Any]) -> list[tuple[int, ...]]:
    if kind == "gen_mlp":
        return _decode_gen_mlp(model, task)
    if kind == "gen_gru":
        return _decode_gen_gru(model, task)
    if kind == "gen_transformer":
        return _decode_gen_transformer(model, task)
    raise ValueError(kind)


def _fit_gen_neural(kind: str, gen_train: dict[str, Any], cfg: dict[str, Any], seed: int):
    torch, nn, F = _torch()
    _seed_torch(seed)
    n = len(gen_train["X"])
    if kind == "gen_mlp":
        hidden = int(cfg["hidden"])

        class GenMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(32, hidden), nn.ReLU(), nn.Linear(hidden, 5 * 8)
                )

            def forward(self, x):
                return self.net(x).view(-1, MAX_PROGRAM_LEN, 8)

        model = GenMLP()
        feat = torch.from_numpy(_gen_xy_onehot(gen_train))
        target = torch.from_numpy(_gen_targets_mlp(gen_train))

        def fit_epoch():
            for start in range(0, n, DENSE_BATCH):
                idx = perm[start:start + DENSE_BATCH]
                opt.zero_grad(set_to_none=True)
                logits = model(feat[idx]).reshape(-1, 8)
                loss = F.cross_entropy(logits, target[idx].reshape(-1))
                loss.backward()
                opt.step()

    elif kind == "gen_gru":
        hidden = int(cfg["hidden"])

        class GenGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(GEN_VOCAB, 16)
                self.enc = nn.GRU(16, hidden, batch_first=True)
                self.dec = nn.GRU(16, hidden, batch_first=True)
                self.head = nn.Linear(hidden, GEN_VOCAB)

            def forward_enc(self, ids_b):
                _, h = self.enc(self.emb(ids_b))
                return h

        model = GenGRU()
        enc_ids = torch.from_numpy(_gen_encoder_ids(gen_train))
        dec_in_np, target_np = _gen_gru_targets(gen_train)
        dec_in = torch.from_numpy(dec_in_np)
        target = torch.from_numpy(target_np)

        def fit_epoch():
            for start in range(0, n, DENSE_BATCH):
                idx = perm[start:start + DENSE_BATCH]
                opt.zero_grad(set_to_none=True)
                h = model.forward_enc(enc_ids[idx])
                out, _ = model.dec(model.emb(dec_in[idx]), h)
                logits = model.head(out)
                loss = F.cross_entropy(
                    logits.reshape(-1, GEN_VOCAB), target[idx].reshape(-1),
                    ignore_index=GEN_PAD,
                )
                loss.backward()
                opt.step()

    elif kind == "gen_transformer":
        d_model = int(cfg["d_model"])

        class GenTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(GEN_VOCAB, d_model)
                self.pos = nn.Embedding(16, d_model)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=2, dim_feedforward=2 * d_model,
                    dropout=0.0, batch_first=True,
                )
                self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
                self.head = nn.Linear(d_model, GEN_VOCAB)
                mask = torch.triu(torch.full((16, 16), float("-inf")), diagonal=1)
                self.register_buffer("causal_mask", mask, persistent=False)

            def forward(self, ids_b):
                T = ids_b.shape[1]
                positions = torch.arange(T, device=ids_b.device)
                x = self.emb(ids_b) + self.pos(positions)[None, :, :]
                h = self.enc(x, mask=self.causal_mask[:T, :T])
                return self.head(h)

        model = GenTransformer()
        seq_np = _gen_transformer_seq(gen_train, 16)
        seq_t = torch.from_numpy(seq_np)
        inp_ids = seq_t[:, :-1]
        tgt_ids = seq_t[:, 1:]
        pos = torch.arange(15)[None, :].expand(n, -1)
        loss_mask = (tgt_ids != GEN_PAD) & (pos >= 10)

        def fit_epoch():
            for start in range(0, n, DENSE_BATCH):
                idx = perm[start:start + DENSE_BATCH]
                opt.zero_grad(set_to_none=True)
                logits = model(inp_ids[idx])
                mask_b = loss_mask[idx]
                loss = F.cross_entropy(logits[mask_b], tgt_ids[idx][mask_b])
                loss.backward()
                opt.step()

    else:
        raise ValueError(kind)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    gen = torch.Generator().manual_seed(TORCH_SEED_BASE + int(seed))
    steps = 0
    model.train()
    for _ in range(int(cfg["epochs"])):
        perm = torch.randperm(n, generator=gen)
        fit_epoch()
        steps += (n + DENSE_BATCH - 1) // DENSE_BATCH
    params = int(sum(p.numel() for p in model.parameters()))
    info = {
        "kind": kind, **{k: cfg[k] for k in cfg}, "seed": int(seed),
        "params": params, "steps": int(steps), "batch_size": DENSE_BATCH,
    }
    return model, info


def fit_gen_baseline(kind: str, gen_train: dict[str, Any], cfg: dict[str, Any], seed: int):
    if kind in ("gen_mlp", "gen_gru", "gen_transformer"):
        return _fit_gen_neural(kind, gen_train, cfg, seed)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Logical resource counts (protocol section 7)
# ---------------------------------------------------------------------------


def exec_logical_counts(kind: str, fit_info: dict[str, Any], train_task: dict[str, Any],
                        test_task: dict[str, Any]) -> dict[str, Any]:
    n_train, n_test = len(train_task["X"]), len(test_task["X"])
    epochs = int(fit_info["epochs"])
    params = int(fit_info["params"])
    if kind == "dense_mlp":
        h = int(fit_info["hidden"])
        per = 51 * h + h * 16
        train_macs = n_train * epochs * per
        infer_macs = n_test * per
        mac_note = "51*h + h*16 per sample; bias adds excluded"
    elif kind == "dense_gru":
        h = int(fit_info["hidden"])
        T = 10  # padded token sequence length (ops up to 5 + SEP + 4 tokens)
        per = T * 3 * h * (16 + h) + h * 16
        train_macs = n_train * epochs * per
        infer_macs = n_test * per
        mac_note = "T=10 padded steps * 3*h*(16+h) + h*16 head per sample; embeddings excluded"
    elif kind == "tiny_transformer":
        d = int(fit_info["d_model"])
        T = 10
        per_layer = 8 * d * d + 2 * T * d
        per = 2 * T * per_layer + 16 * d
        train_macs = n_train * epochs * per
        infer_macs = n_test * per
        mac_note = "2 layers x T=10 tokens x (8*d^2 + 2*T*d) + 16*d head per sample; biases/norms excluded"
    else:
        raise ValueError(kind)
    return {
        "logical_forward_macs": int(train_macs + infer_macs),
        "logical_update_writes": int(fit_info["steps"] * params),
        "parameters": int(params),
        "model_bytes": int(params * 4),
        "training_examples": int(n_train),
        "training_data_bytes": int(raw_data_bytes(train_task)),
        "notes": {
            "mac_formula": mac_note,
            "training_forward_macs": int(train_macs),
            "inference_forward_macs": int(infer_macs),
            "epochs_processed_examples": int(n_train * epochs),
            "logical_update_writes_note": "optimizer steps x trainable params; Adam moment buffers excluded",
        },
    }


def gen_logical_counts(kind: str, fit_info: dict[str, Any], gen_train: dict[str, Any],
                       test_task: dict[str, Any]) -> dict[str, Any]:
    n_train, n_test = len(gen_train["X"]), len(test_task["X"])
    epochs = int(fit_info["epochs"])
    params = int(fit_info["params"])
    if kind == "gen_mlp":
        h = int(fit_info["hidden"])
        per = 32 * h + h * 40
        train_macs = n_train * epochs * per
        infer_macs = n_test * per
        mac_note = "32*h + h*40 per sample"
    elif kind == "gen_gru":
        h = int(fit_info["hidden"])
        enc = 9 * 3 * h * (16 + h)
        dec_step = 3 * h * (16 + h) + 14 * h
        train_per = enc + 3 * dec_step
        inf_per = enc + 5 * dec_step
        train_macs = n_train * epochs * train_per
        infer_macs = n_test * inf_per
        mac_note = "encoder 9 steps + 3 padded teacher-forcing decoder steps (train); +5 max greedy decoder steps (inference)"
    elif kind == "gen_transformer":
        d = int(fit_info["d_model"])
        T_tr = 16
        train_per = 2 * T_tr * (8 * d * d + 2 * T_tr * d) + T_tr * d * 14
        train_macs = n_train * epochs * train_per
        infer_per = sum(
            2 * T * (8 * d * d + 2 * T * d) + T * d * 14 for T in range(11, 16)
        )
        infer_macs = n_test * infer_per
        mac_note = "T=16 training sequence; inference sums 5 greedy steps over prefix lengths 11..15; head applied at all positions"
    else:
        raise ValueError(kind)
    return {
        "logical_forward_macs": int(train_macs + infer_macs),
        "logical_update_writes": int(fit_info["steps"] * params),
        "parameters": int(params),
        "model_bytes": int(params * 4),
        "training_examples": int(n_train),
        "training_data_bytes": int(raw_data_bytes(gen_train)),
        "notes": {
            "mac_formula": mac_note,
            "training_forward_macs": int(train_macs),
            "inference_forward_macs": int(infer_macs),
            "epochs_processed_examples": int(n_train * epochs),
            "logical_update_writes_note": "optimizer steps x trainable params; Adam buffers excluded",
        },
    }
