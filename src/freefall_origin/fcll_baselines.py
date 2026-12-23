"""Conventional sequence-to-sequence baselines for FCLL Stage 0.

Two dense PyTorch baselines trained with backprop + Adam (CPU):
  tiny_transformer : small encoder-decoder Transformer
  dense_mlp        : attention-free pooled-encoder + per-token MLP decoder

Stage 0 testbed sanity only; no capability claim.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fcll import BOS, EOS, PAD

BASE_MODEL = 10_500_000
MODEL_KINDS = ["tiny_transformer", "dense_mlp"]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 48, nhead: int = 4,
                 ff: int = 96, layers: int = 1, max_len: int = 96):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=0.0, batch_first=True)
        self.dec = nn.TransformerDecoder(dec_layer, num_layers=layers)
        self.head = nn.Linear(d_model, vocab_size)

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        pad_mask = src.eq(PAD)
        x = self.emb(src) + self.pos[:, : src.size(1), :]
        return self.enc(x, src_key_padding_mask=pad_mask)

    def decode(self, memory: torch.Tensor, tgt_in: torch.Tensor,
               src_pad_mask: torch.Tensor) -> torch.Tensor:
        L = tgt_in.size(1)
        x = self.emb(tgt_in) + self.pos[:, :L, :]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=tgt_in.device), diagonal=1)
        out = self.dec(x, memory, tgt_mask=mask, memory_key_padding_mask=src_pad_mask)
        return self.head(out)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src), tgt_in, src.eq(PAD))


class Seq2SeqMLP(nn.Module):
    """Pooled-encoder dense MLP decoder (no attention)."""

    def __init__(self, vocab_size: int, d_model: int = 48, hidden: int = 128,
                 max_len: int = 96):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, mean=0.0, std=0.02)
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.ReLU(), nn.Linear(hidden, vocab_size))

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        x = self.emb(src) + self.pos[:, : src.size(1), :]
        mask = src.ne(PAD).unsqueeze(-1).to(x.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (x * mask).sum(dim=1) / denom

    def decode(self, memory: torch.Tensor, tgt_in: torch.Tensor,
               src_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        del src_pad_mask
        L = tgt_in.size(1)
        src_ctx = memory.unsqueeze(1).expand(-1, L, -1)
        tgt = self.emb(tgt_in) + self.pos[:, :L, :]
        return self.net(torch.cat([src_ctx, tgt], dim=-1))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(src), tgt_in)


def build_model(kind: str, vocab_size: int, cfg: dict[str, Any]) -> nn.Module:
    if kind == "tiny_transformer":
        d_model = int(cfg.get("d_model", 48))
        return Seq2SeqTransformer(
            vocab_size, d_model=d_model, nhead=int(cfg.get("nhead", 4)),
            ff=int(cfg.get("ff", 2 * d_model)), layers=int(cfg.get("layers", 1)),
            max_len=int(cfg.get("max_len", 96)),
        )
    if kind == "dense_mlp":
        return Seq2SeqMLP(
            vocab_size, d_model=int(cfg.get("d_model", 48)),
            hidden=int(cfg.get("hidden", 128)), max_len=int(cfg.get("max_len", 96)),
        )
    raise ValueError(kind)


def _tgt_in_from_tgt(tgt: torch.Tensor) -> torch.Tensor:
    bos = torch.full((tgt.size(0), 1), BOS, dtype=torch.long, device=tgt.device)
    return torch.cat([bos, tgt[:, :-1]], dim=1)


@torch.no_grad()
def evaluate_model(model: nn.Module, data: dict[str, Any],
                   batch_size: int = 128) -> dict[str, float]:
    model.eval()
    src_np = data["src"]
    tgt_np = data["tgt"]
    n = len(src_np)
    exact_ok = 0
    total_tok_ok = 0
    total_tok = 0
    losses: list[float] = []
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        src = torch.from_numpy(src_np[sl]).long()
        tgt = torch.from_numpy(tgt_np[sl]).long()
        tgt_in = _tgt_in_from_tgt(tgt)
        logits = model(src, tgt_in)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)
        losses.append(float(loss.item()))
        memory = model.encode(src)
        pad_mask = src.eq(PAD)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)
        max_new = int(tgt.size(1))
        finished = torch.zeros(src.size(0), dtype=torch.bool)
        for _ in range(max_new):
            out = model.decode(memory, ys, pad_mask)
            nxt = out[:, -1, :].argmax(dim=-1)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt.eq(EOS)
            if bool(finished.all()):
                break
        for i in range(src.size(0)):
            pred_ids = ys[i, 1:].tolist()
            gold_ids = tgt[i].tolist()
            # trim at EOS (exclusive) or PAD for gold; pred similarly
            if EOS in pred_ids:
                pred_ids = pred_ids[: pred_ids.index(EOS)]
            gold = gold_ids[: gold_ids.index(EOS)] if EOS in gold_ids else [g for g in gold_ids if g != PAD]
            if gold_ids and EOS not in gold_ids:
                gold = [g for g in gold_ids if g != PAD]
            if pred_ids == gold:
                exact_ok += 1
            m = min(len(pred_ids), len(gold))
            total_tok_ok += sum(1 for a, b in zip(pred_ids[:m], gold[:m]) if a == b)
            total_tok += len(gold)
    return {
        "exact_acc": float(exact_ok / max(n, 1)),
        "token_acc": float(total_tok_ok / max(total_tok, 1)),
        "loss": float(np.mean(losses)) if losses else 0.0,
    }


@torch.no_grad()
def greedy_exact_accuracy(model: nn.Module, data: dict[str, Any],
                          batch_size: int = 128) -> float:
    """Greedy-decode exact accuracy (no loss); used by unit-deletion ablations."""
    model.eval()
    src_np = data["src"]
    tgt_np = data["tgt"]
    n = len(src_np)
    exact_ok = 0
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        src = torch.from_numpy(src_np[sl]).long()
        tgt = torch.from_numpy(tgt_np[sl]).long()
        memory = model.encode(src)
        pad_mask = src.eq(PAD)
        ys = torch.full((src.size(0), 1), BOS, dtype=torch.long)
        max_new = int(tgt.size(1))
        finished = torch.zeros(src.size(0), dtype=torch.bool)
        for _ in range(max_new):
            out = model.decode(memory, ys, pad_mask)
            nxt = out[:, -1, :].argmax(dim=-1)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt.eq(EOS)
            if bool(finished.all()):
                break
        for i in range(src.size(0)):
            pred_ids = ys[i, 1:].tolist()
            gold_ids = tgt[i].tolist()
            if EOS in pred_ids:
                pred_ids = pred_ids[: pred_ids.index(EOS)]
            gold = gold_ids[: gold_ids.index(EOS)] if EOS in gold_ids else [
                g for g in gold_ids if g != PAD]
            if pred_ids == gold:
                exact_ok += 1
    return float(exact_ok / max(n, 1))


@torch.no_grad()
def collect_encoder_representations(model: nn.Module, data: dict[str, Any],
                                    batch_size: int = 128) -> np.ndarray:
    """Pooled encoder representation per example: mean over non-pad tokens."""
    model.eval()
    src_np = data["src"]
    out = []
    for start in range(0, len(src_np), batch_size):
        src = torch.from_numpy(src_np[start:start + batch_size]).long()
        memory = model.encode(src)
        if memory.dim() == 3:
            mask = src.ne(PAD).unsqueeze(-1).to(memory.dtype)
            pooled = (memory * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        elif memory.dim() == 2:
            pooled = memory
        else:
            raise ValueError(f"unexpected encoder shape {tuple(memory.shape)}")
        out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0)


def linear_probe_accuracy(train_x: np.ndarray, train_y: np.ndarray,
                          eval_x: np.ndarray, eval_y: np.ndarray, *,
                          ridge: float = 1.0) -> dict[str, Any]:
    """Standardized linear ridge probe; fit on train, score on eval.

    Closed-form NumPy ridge classifier (no sklearn dependency): one-hot
    regression with an unpenalized bias; prediction is argmax of linear scores.
    """
    train_y = np.asarray(train_y, dtype=np.int64)
    eval_y = np.asarray(eval_y, dtype=np.int64)
    classes = np.unique(train_y)
    out: dict[str, Any] = {
        "accuracy": None, "coverage": 0.0, "n_train": int(len(train_y)),
        "n_eval": int(len(eval_y)), "n_classes": int(len(classes)),
        "n_eval_used": 0, "probe_type": "ridge_linear", "ridge": float(ridge),
    }
    if len(classes) < 2:
        return out
    eval_mask = np.isin(eval_y, classes)
    if not bool(eval_mask.any()):
        return out
    train_x = np.asarray(train_x, dtype=np.float64)
    eval_x = np.asarray(eval_x, dtype=np.float64)
    mu = train_x.mean(axis=0)
    sd = train_x.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    xtr = (train_x - mu) / sd
    xev = (eval_x[eval_mask] - mu) / sd
    a_tr = np.concatenate([xtr, np.ones((len(xtr), 1))], axis=1)
    a_ev = np.concatenate([xev, np.ones((len(xev), 1))], axis=1)
    y_onehot = np.zeros((len(xtr), len(classes)), dtype=np.float64)
    for j, c in enumerate(classes):
        y_onehot[train_y == c, j] = 1.0
    reg = np.eye(a_tr.shape[1]) * float(ridge)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(a_tr.T @ a_tr + reg, a_tr.T @ y_onehot)
    pred = classes[np.argmax(a_ev @ w, axis=1)]
    out.update({
        "accuracy": float((pred == eval_y[eval_mask]).mean()),
        "coverage": float(eval_mask.mean()),
        "n_eval_used": int(eval_mask.sum()),
    })
    return out


def _unit_probe_target(model: nn.Module) -> tuple[nn.Module, str]:
    if isinstance(model, Seq2SeqMLP):
        return model.net[0], "mlp_hidden"
    if isinstance(model, Seq2SeqTransformer):
        return model.enc.layers[0].linear1, "encoder_ff"
    raise TypeError(f"unsupported model type {type(model)!r}")


def unit_deletion_ablation(model: nn.Module, data: dict[str, Any],
                           batch_size: int = 128,
                           max_units: int | None = None) -> dict[str, Any]:
    """Zero each hidden unit in the MLP hidden layer / encoder FF layer in turn."""
    layer, kind = _unit_probe_target(model)
    n_units = int(layer.out_features)
    n_test = n_units if max_units is None else min(n_units, int(max_units))
    base = greedy_exact_accuracy(model, data, batch_size)
    drops: list[float] = []
    state: dict[str, int | None] = {"unit": None}

    def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        del module, inputs
        idx = state["unit"]
        if idx is None:
            return output
        y = output.clone()
        if y.dim() == 3:
            y[..., idx] = 0.0
        elif y.dim() == 2:
            y[:, idx] = 0.0
        else:
            raise ValueError(f"unexpected hook output shape {tuple(y.shape)}")
        return y

    handle = layer.register_forward_hook(hook)
    try:
        for i in range(n_test):
            state["unit"] = i
            acc = greedy_exact_accuracy(model, data, batch_size)
            drops.append(float(base - acc))
        state["unit"] = None
    finally:
        state["unit"] = None
        handle.remove()
    arr = np.asarray(drops, dtype=float)
    top = np.argsort(-arr)[:5]
    return {
        "unit_kind": kind, "layer_out_features": n_units,
        "n_units_tested": n_test, "baseline_exact_acc": float(base),
        "mean_drop": float(arr.mean()), "max_drop": float(arr.max()),
        "min_drop": float(arr.min()),
        "n_units_drop_gt_0": int((arr > 0.0).sum()),
        "n_units_drop_ge_0.05": int((arr >= 0.05).sum()),
        "top_units": [{"unit": int(i), "drop": float(arr[i])} for i in top],
        "informative": bool(base >= 0.50),
    }


def train_fcll_model(kind: str, train_data: dict[str, Any],
                     eval_sets: dict[str, dict[str, Any]], cfg: dict[str, Any],
                     seed: int) -> tuple[nn.Module, dict[str, Any]]:
    torch.set_num_threads(int(cfg.get("threads", 1)))
    torch.manual_seed(BASE_MODEL + int(seed))
    model = build_model(kind, train_data["vocab"].size, cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("lr", 0.003)),
                           weight_decay=float(cfg.get("weight_decay", 0.0)))
    src_all = torch.from_numpy(train_data["src"]).long()
    tgt_all = torch.from_numpy(train_data["tgt"]).long()
    n = len(src_all)
    batch_size = int(cfg.get("batch_size", 32))
    epochs = int(cfg.get("epochs", 10))
    shuffle_rng = np.random.default_rng(BASE_MODEL + 700 + int(seed))
    history: list[dict[str, Any]] = []
    train_wall = 0.0
    train_cpu = 0.0
    steps = 0
    init_eval = {k: evaluate_model(model, d) for k, d in eval_sets.items()}
    history.append({"epoch": 0, "step": 0, "train_loss": None, "eval": init_eval})
    last_loss = float("nan")
    for epoch in range(1, epochs + 1):
        model.train()
        perm = shuffle_rng.permutation(n)
        losses = []
        t0 = time.perf_counter()
        c0 = time.process_time()
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            src = src_all[idx]
            tgt = tgt_all[idx]
            tgt_in = _tgt_in_from_tgt(tgt)
            opt.zero_grad(set_to_none=True)
            logits = model(src, tgt_in)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=PAD)
            loss.backward()
            opt.step()
            steps += 1
            losses.append(float(loss.item()))
        train_wall += time.perf_counter() - t0
        train_cpu += time.process_time() - c0
        last_loss = float(np.mean(losses)) if losses else float("nan")
        ev = {k: evaluate_model(model, d) for k, d in eval_sets.items()}
        history.append({"epoch": epoch, "step": steps, "train_loss": last_loss, "eval": ev})
    info = {
        "kind": kind, "seed": int(seed), "config": {k: v for k, v in cfg.items()},
        "params": params, "model_bytes": int(4 * params), "steps": int(steps),
        "epochs": int(epochs), "batch_size": int(batch_size),
        "training_examples": int(n), "training_data_bytes": int(train_data["input_bytes"]),
        "examples_seen": int(steps * batch_size),
        "logical_update_writes": int(steps * params * 3),
        "train_wall_seconds": float(train_wall), "train_cpu_seconds": float(train_cpu),
        "final_train_loss": float(last_loss),
        "final_eval": {k: v for k, v in history[-1]["eval"].items()},
        "history": history,
    }
    train_data_eval = evaluate_model(model, train_data)
    info["final_train_exact_acc"] = float(train_data_eval["exact_acc"])
    info["final_train_token_acc"] = float(train_data_eval["token_acc"])
    return model, info


def steps_to_threshold(history: list[dict[str, Any]], split: str,
                       threshold: float = 0.999) -> int | None:
    for rec in history:
        if "eval" in rec and split in rec["eval"]:
            if rec["eval"][split]["exact_acc"] >= threshold:
                return int(rec["step"])
    return None
