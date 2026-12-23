"""FCLL — Fast & Compact Learning Lab (Cycle 6 Stage 0 testbed).

Controlled synthetic mini-language/compositional tasks for studying
conventional backprop training. Stage 0 is dev-only testbed sanity; no
held-out protocol or capability claim. See docs/CYCLE6_PLAN.md.

Tasks:
  greeting_sanity        token-level greeting -> "hi" sanity (NOT evidence)
  rule_induction         few-shot rule induction (4 training rules + 1 held-out rule, k demos)
  compositional_commands prefix mini-language (repeat/reverse/then)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SEEDS_DEV = [60, 61, 62]
SEEDS_HELD_RESERVED = [761, 762, 763, 764, 765]  # Stage 1 held-out (used once)
SEEDS_HELD_RESERVED_STAGE2 = [771, 772, 773, 774, 775]  # Stage 2 fresh held-out (unused before registration)

BASE_GREETING = 10_100_000
BASE_RULE = 10_200_000
BASE_COMMAND = 10_300_000

PAD, BOS, EOS, TO, SEP, QRY = 0, 1, 2, 3, 4, 5
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<to>", "<sep>", "<qry>"]

GREETING_TRAIN_PROMPTS = [
    ("hi",), ("hello",), ("hey",), ("yo",), ("hi", "there"), ("good", "morning"),
    ("greetings",), ("howdy",), ("hi", "friend"), ("hello", "there"),
    ("hey", "you"), ("yo", "there"),
]
GREETING_EVAL_PROMPTS = [
    ("hiya",), ("evening",), ("hi", "again"), ("hello", "friend"),
]
GREETING_RESPONSE = ("hi",)

RULE_NAMES = ["reverse", "rotate_left", "rotate_right", "swap_first_two", "swap_last_two"]
TRAIN_RULE_IDS = (0, 1, 2, 3)
HELD_RULE_ID = 4
HELD_RULE_SPLIT = "eval_unseen_rule"
RULE_ALPHABET = ["a", "b", "c", "d"]
RULE_WORD_LEN_RANGE = (3, 3)

COMMAND_WORDS = ["hi", "hello", "yo", "bye", "ok", "go"]
COMMAND_OPS = ["repeat", "reverse", "then"]
COMMAND_NUMS = ["2", "3"]
COMMAND_TOKENS = COMMAND_WORDS + COMMAND_OPS + COMMAND_NUMS


@dataclass(frozen=True)
class Vocab:
    itos: tuple[str, ...]
    stoi: dict[str, int]

    @classmethod
    def from_tokens(cls, tokens: list[str]) -> "Vocab":
        itos = tuple(SPECIAL_TOKENS + list(tokens))
        return cls(itos=itos, stoi={t: i for i, t in enumerate(itos)})

    @property
    def size(self) -> int:
        return len(self.itos)

    def encode(self, tokens) -> list[int]:
        return [self.stoi[t] for t in tokens]

    def decode(self, ids) -> list[str]:
        return [self.itos[int(i)] for i in ids if int(i) >= len(SPECIAL_TOKENS)]


def _pad(seqs: list[list[int]], pad: int = PAD) -> np.ndarray:
    m = max(len(s) for s in seqs)
    out = np.full((len(seqs), m), pad, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out


def _pack_examples(src_tokens: list[list[str]], tgt_tokens: list[list[str]],
                   vocab: Vocab) -> dict[str, Any]:
    src = _pad([vocab.encode(t) for t in src_tokens])
    tgt = _pad([vocab.encode(t) + [EOS] for t in tgt_tokens])
    return {
        "src": src,
        "tgt": tgt,
        "n_examples": int(len(src_tokens)),
        "src_tokens": src_tokens,
        "tgt_tokens": tgt_tokens,
        "input_bytes": int(src.nbytes + tgt.nbytes),
    }


# ---------------------------------------------------------------------------
# Task 1: greeting sanity (NOT evidence)
# ---------------------------------------------------------------------------

def greeting_vocab() -> Vocab:
    words = sorted({w for p in GREETING_TRAIN_PROMPTS + GREETING_EVAL_PROMPTS for w in p}
                   | set(GREETING_RESPONSE))
    return Vocab.from_tokens(words)


def make_greeting_data(seed: int, split: str = "train") -> dict[str, Any]:
    del seed  # deterministic tiny sanity task
    prompts = GREETING_TRAIN_PROMPTS if split == "train" else GREETING_EVAL_PROMPTS
    vocab = greeting_vocab()
    src = [list(p) for p in prompts]
    tgt = [list(GREETING_RESPONSE) for _ in prompts]
    data = _pack_examples(src, tgt, vocab)
    data.update({"task": "greeting_sanity", "split": split, "vocab": vocab,
                 "sanity_only": True})
    return data


# ---------------------------------------------------------------------------
# Task 2: few-shot novel rule/word induction
# ---------------------------------------------------------------------------

def rule_vocab() -> Vocab:
    return Vocab.from_tokens(RULE_ALPHABET)


def apply_rule(rule_id: int, word: list[str]) -> list[str]:
    if rule_id == 0:  # reverse
        return list(reversed(word))
    if rule_id == 1:  # rotate_left
        return list(word[1:]) + list(word[:1])
    if rule_id == 2:  # rotate_right
        return list(word[-1:]) + list(word[:-1])
    if rule_id == 3:  # swap_first_two
        w = list(word)
        w[0], w[1] = w[1], w[0]
        return w
    if rule_id == 4:  # swap_last_two (held-out rule at eval)
        w = list(word)
        w[-2], w[-1] = w[-1], w[-2]
        return w
    raise ValueError(rule_id)


def _random_word(rng: np.random.Generator, length: int | None = None) -> list[str]:
    if length is None:
        lo, hi = RULE_WORD_LEN_RANGE
        length = int(rng.integers(lo, hi + 1))
    return [RULE_ALPHABET[int(i)] for i in rng.integers(0, len(RULE_ALPHABET), size=length)]


def make_rule_induction_data(seed: int, split: str = "train", n_episodes: int = 256,
                             k_demos: int = 3, offset: int = 0) -> dict[str, Any]:
    """Each episode: k demo pairs from a hidden rule + a query; predict query target.

    train/eval/alt use only TRAIN_RULE_IDS; split='eval_unseen_rule' uses only
    HELD_RULE_ID (an unseen rule that must be induced from the in-context demos).
    """
    split_offsets = {"train": 0, "eval": 1, HELD_RULE_SPLIT: 2, "eval_alt": 3}
    rng = np.random.default_rng(BASE_RULE + int(seed) * 100 + split_offsets.get(split, 9) + offset)
    vocab = rule_vocab()
    src_tokens: list[list[str]] = []
    tgt_tokens: list[list[str]] = []
    rules: list[int] = []
    unseen = split == HELD_RULE_SPLIT
    for _ in range(n_episodes):
        r = (HELD_RULE_ID if unseen
             else TRAIN_RULE_IDS[int(rng.integers(0, len(TRAIN_RULE_IDS)))])
        ctx: list[str] = []
        for _d in range(k_demos):
            a = _random_word(rng)
            b = apply_rule(r, a)
            ctx.extend(a + ["<to>"] + b + ["<sep>"])
        q = _random_word(rng)
        ctx.extend(q + ["<qry>"])
        src_tokens.append(ctx)
        tgt_tokens.append(apply_rule(r, q))
        rules.append(r)
    data = _pack_rule_examples(src_tokens, tgt_tokens, vocab)
    data.update({"task": "rule_induction", "split": split, "vocab": vocab,
                 "k_demos": int(k_demos), "n_rules": len(RULE_NAMES),
                 "train_rule_ids": list(TRAIN_RULE_IDS), "held_rule_id": HELD_RULE_ID,
                 "rule_ids": np.asarray(rules, dtype=np.int64)})
    return data


def _pack_rule_examples(src_tokens: list[list[str]], tgt_tokens: list[list[str]],
                        vocab: Vocab) -> dict[str, Any]:
    # markers <to>, <sep>, <qry> are encoded directly by special ids
    special = {"<to>": TO, "<sep>": SEP, "<qry>": QRY}
    src = []
    for toks in src_tokens:
        ids = [special[t] if t in special else vocab.stoi[t] for t in toks]
        src.append(ids)
    src_arr = _pad(src)
    tgt_arr = _pad([vocab.encode(t) + [EOS] for t in tgt_tokens])
    return {
        "src": src_arr, "tgt": tgt_arr, "n_examples": int(len(src_tokens)),
        "src_tokens": src_tokens, "tgt_tokens": tgt_tokens,
        "input_bytes": int(src_arr.nbytes + tgt_arr.nbytes),
    }


# ---------------------------------------------------------------------------
# Task 3: compositional command mini-language (prefix repeat/reverse/then)
# ---------------------------------------------------------------------------

def command_vocab() -> Vocab:
    return Vocab.from_tokens(COMMAND_TOKENS)


def eval_command_expr(expr: Any) -> list[str]:
    if isinstance(expr, str):
        return [expr]
    op = expr[0]
    if op == "reverse":
        return list(reversed(eval_command_expr(expr[1])))
    if op == "repeat":
        return eval_command_expr(expr[2]) * int(expr[1])
    if op == "then":
        return eval_command_expr(expr[1]) + eval_command_expr(expr[2])
    raise ValueError(op)


def serialize_command_expr(expr: Any) -> list[str]:
    if isinstance(expr, str):
        return [expr]
    out = [expr[0]]
    for child in expr[1:]:
        out.extend(serialize_command_expr(child))
    return out


def _gen_command_expr(rng: np.random.Generator, depth: int, words: list[str]) -> Any:
    if depth <= 0:
        return words[int(rng.integers(0, len(words)))]
    op = ["reverse", "repeat", "then"][int(rng.integers(0, 3))]
    if op == "reverse":
        return ("reverse", _gen_command_expr(rng, depth - 1, words))
    if op == "repeat":
        return ("repeat", COMMAND_NUMS[int(rng.integers(0, len(COMMAND_NUMS)))],
                _gen_command_expr(rng, depth - 1, words))
    return ("then", _gen_command_expr(rng, depth - 1, words),
            _gen_command_expr(rng, depth - 1, words))


def _sample_command_expr(rng: np.random.Generator, depth: int, words: list[str],
                         max_in: int = 32, max_out: int = 16) -> Any:
    for _ in range(200):
        e = _gen_command_expr(rng, depth, words)
        inp = serialize_command_expr(e)
        out = eval_command_expr(e)
        if len(inp) <= max_in and len(out) <= max_out:
            return e
    return words[0]


def make_command_data(seed: int, split: str = "train", n_examples: int = 512,
                      depths: tuple[int, ...] = (0, 1, 2), renamed: bool = False,
                      offset: int = 0) -> dict[str, Any]:
    split_offsets = {"train": 0, "seen_depth": 1, "unseen_depth": 2, "renamed_words": 3,
                     "extrap_depth": 4}
    rng = np.random.default_rng(BASE_COMMAND + int(seed) * 100 + split_offsets.get(split, 9) + offset)
    vocab = command_vocab()
    words = list(COMMAND_WORDS)
    mapping = None
    if renamed:
        # fixed derangement of the command words (applied to leaves only)
        perm = np.roll(np.arange(len(words)), 1)
        mapping = {words[i]: words[int(perm[i])] for i in range(len(words))}
    src_tokens: list[list[str]] = []
    tgt_tokens: list[list[str]] = []
    used_depths: list[int] = []
    for _ in range(n_examples):
        d = int(depths[int(rng.integers(0, len(depths)))])
        e = _sample_command_expr(rng, d, words)

        def rename(x: Any) -> Any:
            if isinstance(x, str):
                return mapping[x] if mapping is not None and x in mapping else x
            return (x[0],) + tuple(rename(c) for c in x[1:])

        if mapping is not None:
            e = rename(e)
        src_tokens.append(serialize_command_expr(e))
        tgt_tokens.append(eval_command_expr(e))
        used_depths.append(d)
    data = _pack_examples(src_tokens, tgt_tokens, vocab)
    data.update({"task": "compositional_commands", "split": split, "vocab": vocab,
                 "depths": used_depths, "renamed": bool(renamed)})
    return data


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def data_summary(data: dict[str, Any]) -> dict[str, Any]:
    src, tgt = data["src"], data["tgt"]
    src_lens = (src != PAD).sum(axis=1)
    tgt_lens = (tgt != PAD).sum(axis=1)
    out = {
        "task": data["task"], "split": data["split"], "n_examples": int(src.shape[0]),
        "src_max_len": int(src.shape[1]), "tgt_max_len": int(tgt.shape[1]),
        "src_len_mean": float(src_lens.mean()), "tgt_len_mean": float(tgt_lens.mean()),
        "vocab_size": int(data["vocab"].size), "input_bytes": int(data["input_bytes"]),
    }
    if "k_demos" in data:
        out["k_demos"] = int(data["k_demos"])
    if "depths" in data:
        out["depth_mean"] = float(np.mean(data["depths"]))
        out["depth_counts"] = {str(d): int(sum(1 for x in data["depths"] if x == d))
                               for d in sorted(set(data["depths"]))}
    return out
