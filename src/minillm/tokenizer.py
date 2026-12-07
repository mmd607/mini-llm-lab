"""Byte-pair encoding, written from scratch.

Pre-tokenisation follows GPT-2: text is split on spaces and every word after the first carries its leading
space (shown here as a plain ' '), so merges never cross word boundaries. Training is incremental: only words
that contain the merged pair are updated, and pair counts are adjusted by difference.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPECIALS = ["<pad>", "<bos>"]
PAD, BOS = 0, 1


class BPE:
    def __init__(self, merges: list[tuple[str, str]] | None = None, alphabet: list[str] | None = None):
        self.merges = list(merges or [])
        self.alphabet = sorted(alphabet or [])
        self._build()

    # ---------- training ----------
    @classmethod
    def train(cls, word_counts: dict[str, int], vocab_size: int) -> "BPE":
        """word_counts: pre-tokenised words (with leading space where applicable) -> frequency."""
        alphabet = sorted({ch for w in word_counts for ch in w})
        n_merges = vocab_size - len(SPECIALS) - len(alphabet)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {len(SPECIALS) + len(alphabet)}")
        words = [list(w) for w in word_counts]
        freq = list(word_counts.values())
        pairs: Counter = Counter()
        where: dict[tuple[str, str], set[int]] = defaultdict(set)
        for i, sym in enumerate(words):
            for p in zip(sym, sym[1:]):
                pairs[p] += freq[i]
                where[p].add(i)
        merges = []
        for _ in range(n_merges):
            if not pairs:
                break
            best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]  # deterministic tie-break
            if pairs[best] <= 0:
                break
            merges.append(best)
            a, b = best
            for i in list(where[best]):
                sym = words[i]
                old = list(zip(sym, sym[1:]))
                new, j = [], 0
                while j < len(sym):
                    if j < len(sym) - 1 and sym[j] == a and sym[j + 1] == b:
                        new.append(a + b)
                        j += 2
                    else:
                        new.append(sym[j])
                        j += 1
                for p in old:
                    pairs[p] -= freq[i]
                    if pairs[p] <= 0:
                        del pairs[p]
                for p in zip(new, new[1:]):
                    pairs[p] += freq[i]
                    where[p].add(i)
                words[i] = new
            where.pop(best, None)
            pairs.pop(best, None)
        return cls(merges, alphabet)

    # ---------- encoding ----------
    def _build(self):
        self.vocab = SPECIALS + self.alphabet + ["".join(m) for m in self.merges]
        self.id_of = {t: i for i, t in enumerate(self.vocab)}
        self.rank = {m: r for r, m in enumerate(self.merges)}
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.vocab)

    def encode_word(self, w: str) -> list[int]:
        if w in self._cache:
            return self._cache[w]
        sym = list(w)
        while len(sym) > 1:
            ranks = [self.rank.get(p, 1 << 30) for p in zip(sym, sym[1:])]
            r = min(ranks)
            if r == 1 << 30:
                break
            k = ranks.index(r)
            sym = sym[:k] + [sym[k] + sym[k + 1]] + sym[k + 2:]
        ids = [self.id_of[s] for s in sym]
        self._cache[w] = ids
        return ids

    def encode(self, text: str, bos: bool = True) -> list[int]:
        out = [BOS] if bos else []
        for i, w in enumerate(text.split(" ")):
            out += self.encode_word(w if i == 0 else " " + w)
        return out

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIALS))

    # ---------- fast path for the synthetic corpus ----------
    def word_tables(self, words: list[str]):
        """Per word id: token ids without / with leading space, padded, plus lengths."""
        enc0 = [self.encode_word(w) for w in words]
        enc1 = [self.encode_word(" " + w) for w in words]
        L = max(max(map(len, enc0)), max(map(len, enc1)))
        t0, t1 = np.full((len(words), L), PAD, np.int32), np.full((len(words), L), PAD, np.int32)
        for i, (a, b) in enumerate(zip(enc0, enc1)):
            t0[i, : len(a)], t1[i, : len(b)] = a, b
        return t0, np.array(list(map(len, enc0))), t1, np.array(list(map(len, enc1)))

    def encode_docs(self, docs: np.ndarray, tables) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised encoding of (N, W) word-id documents into right-padded (N, T) token ids with BOS,
        plus each row's length. Identical to calling encode() on each document's text."""
        t0, l0, t1, l1 = tables
        N, W = docs.shape
        tok = t1[docs]                                     # (N, W, L)
        lens = l1[docs]
        tok[:, 0], lens[:, 0] = t0[docs[:, 0]], l0[docs[:, 0]]
        valid = np.arange(tok.shape[2])[None, None, :] < lens[..., None]
        row_len = lens.sum(1) + 1
        out = np.full((N, row_len.max()), PAD, np.int32)
        out[:, 0] = BOS
        col = np.cumsum(valid.reshape(N, -1), 1) - 1 + 1   # +1 for BOS
        rows = np.broadcast_to(np.arange(N)[:, None], col.shape)
        flat_valid = valid.reshape(N, -1)
        out[rows[flat_valid], col[flat_valid]] = tok.reshape(N, -1)[flat_valid]
        return out, row_len

    # ---------- persistence ----------
    def save(self, path: Path):
        Path(path).write_text(json.dumps({"alphabet": self.alphabet, "merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> "BPE":
        d = json.loads(Path(path).read_text())
        return cls([tuple(m) for m in d["merges"]], d["alphabet"])


def corpus_word_counts(lang_words: list[str], docs: np.ndarray) -> dict[str, int]:
    """Pre-tokenised word frequencies of a corpus of word-id documents."""
    first = np.bincount(docs[:, 0], minlength=len(lang_words))
    rest = np.bincount(docs[:, 1:].ravel(), minlength=len(lang_words))
    out = {}
    for i, w in enumerate(lang_words):
        if first[i]:
            out[w] = int(first[i])
        if rest[i]:
            out[" " + w] = int(rest[i])
    return out
