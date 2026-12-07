"""Interpolated Kneser-Ney word n-gram model: the classical baseline a small transformer has to beat."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


class KneserNey:
    def __init__(self, order: int = 3, discount: float = 0.75):
        self.n, self.d = order, discount

    def fit(self, docs: np.ndarray, vocab_size: int) -> "KneserNey":
        self.V = vocab_size
        self.counts = [Counter() for _ in range(self.n + 1)]          # counts[k][(ctx..., w)] for k-grams
        self.ctx_tot = [Counter() for _ in range(self.n + 1)]
        self.ctx_types = [Counter() for _ in range(self.n + 1)]
        cont = defaultdict(set)                                       # w -> set of preceding words
        for doc in docs.tolist():
            for i, w in enumerate(doc):
                for k in range(1, self.n + 1):
                    if i - k + 1 < 0:
                        break
                    self.counts[k][tuple(doc[i - k + 1:i + 1])] += 1
                if i:
                    cont[w].add(doc[i - 1])
        for k in range(2, self.n + 1):
            for g, c in self.counts[k].items():
                self.ctx_tot[k][g[:-1]] += c
                self.ctx_types[k][g[:-1]] += 1
        n_bigram_types = sum(len(s) for s in cont.values())
        self.p_cont = np.full(vocab_size, 0.5 / n_bigram_types)       # tiny floor for unseen words
        for w, s in cont.items():
            self.p_cont[w] = len(s) / n_bigram_types
        self.p_cont /= self.p_cont.sum()
        return self

    def prob(self, ctx: tuple, w: int) -> float:
        p = self.p_cont[w]
        for k in range(2, self.n + 1):
            if len(ctx) < k - 1:
                break
            c = ctx[len(ctx) - (k - 1):]
            tot = self.ctx_tot[k].get(c, 0)
            if tot == 0:
                continue
            cnt = self.counts[k].get(c + (w,), 0)
            lam = self.d * self.ctx_types[k][c] / tot
            p = max(cnt - self.d, 0) / tot + lam * p
        return p

    def log_likelihood(self, docs: np.ndarray, per_position: bool = False):
        out = np.zeros(docs.shape)
        for r, doc in enumerate(docs.tolist()):
            for i, w in enumerate(doc):
                out[r, i] = np.log(self.prob(tuple(doc[max(0, i - self.n + 1):i]), w))
        return out if per_position else out.sum(1)
