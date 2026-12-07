"""Corpus streaming, training loop and evaluation in nats per WORD (comparable across tokenizers and with the
exact HMM likelihood)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .data import HMMLanguage
from .model import GPT, GPTConfig
from .tokenizer import BPE, PAD, corpus_word_counts


@dataclass
class Corpus:
    lang: HMMLanguage
    bpe: BPE
    n_words: int = 128                    # words per document

    def __post_init__(self):
        self.tables = self.bpe.word_tables(self.lang.words)
        self._buf, self._pos = None, 0

    @classmethod
    def build(cls, lang: HMMLanguage, vocab_size: int, n_words: int = 128, seed: int = 0, bpe_docs: int = 4000):
        docs = lang.sample(bpe_docs, n_words, np.random.default_rng(seed + 10_000))
        bpe = BPE.train(corpus_word_counts(lang.words, docs), vocab_size)
        return cls(lang, bpe, n_words)

    def encode(self, docs: np.ndarray) -> np.ndarray:
        return self.bpe.encode_docs(docs, self.tables)[0]

    def batch(self, n_docs: int, rng: np.random.Generator, chunk: int = 4096) -> torch.Tensor:
        """Fresh documents, sampled and encoded in large chunks (sampling cost is per step, not per document)."""
        if self._buf is None or self._pos + n_docs > len(self._buf):
            self._buf, self._pos = self.encode(self.lang.sample(max(chunk, n_docs), self.n_words, rng)), 0
        x = self._buf[self._pos:self._pos + n_docs]
        self._pos += n_docs
        x = x[:, : int((x != PAD).sum(1).max())]
        return torch.from_numpy(x.astype(np.int64))

    def tokens_per_word(self, docs: np.ndarray) -> float:
        return float(((self.encode(docs) != PAD).sum() - len(docs)) / docs.size)


def token_word_index(corpus: Corpus, docs: np.ndarray, T: int) -> np.ndarray:
    """(N, T) index of the word each *target* token belongs to (-1 for padding)."""
    t0, l0, t1, l1 = corpus.tables
    lens = l1[docs].copy()
    lens[:, 0] = l0[docs[:, 0]]
    out = np.full((len(docs), T), -1, np.int64)
    for r in range(len(docs)):
        w = np.repeat(np.arange(docs.shape[1]), lens[r])
        out[r, : len(w)] = w
    return out


@torch.no_grad()
def evaluate(model: GPT, corpus: Corpus, docs: np.ndarray, device, batch: int = 256, per_position: bool = False):
    """Mean nats per word (and optionally nats at each word position) on fixed test documents."""
    model.eval()
    toks = corpus.encode(docs)
    T = toks.shape[1] - 1
    widx = token_word_index(corpus, docs, T)
    per_word = np.zeros(docs.shape)
    for s in range(0, len(docs), batch):
        x = torch.from_numpy(toks[s:s + batch].astype(np.int64)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none").cpu().numpy()
        wi = widx[s:s + batch]
        for r in range(len(nll)):
            m = wi[r] >= 0
            per_word[s + r] = np.bincount(wi[r][m], weights=nll[r][m], minlength=docs.shape[1])
    model.train()
    return (per_word.mean(0) if per_position else float(per_word.sum(1).mean() / docs.shape[1]))


@dataclass
class TrainResult:
    model: GPT
    history: list = field(default_factory=list)   # (tokens_seen, train_loss_per_token, eval_nats_per_word)
    seconds: float = 0.0
    tokens: int = 0


def train(cfg: GPTConfig | GPT, corpus: Corpus, n_tokens: float, device, batch_docs: int = 16, lr: float = 3e-3,
          warmup_frac: float = 0.05, weight_decay: float = 0.1, eval_docs: np.ndarray | None = None,
          n_evals: int = 8, seed: int = 0, verbose: bool = False, params=None) -> TrainResult:
    """AdamW + linear warm-up + cosine decay, bf16 autocast on GPU, grad clipping. Data is freshly sampled
    every step (no example is seen twice), as in scaling-law studies."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    corpus._buf = None
    model = cfg if isinstance(cfg, GPT) else GPT(cfg)
    model.to(device).train()
    params = [p for p in (params or model.parameters()) if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    tok_per_step = batch_docs * corpus.n_words * corpus.tokens_per_word(corpus.lang.sample(64, corpus.n_words, rng))
    steps = max(1, int(n_tokens / tok_per_step))
    warm = max(1, int(warmup_frac * steps))
    eval_at = set(np.unique(np.linspace(0, steps - 1, n_evals).astype(int))) if eval_docs is not None else set()
    res = TrainResult(model)
    t0, seen, run = time.time(), 0, None
    for step in range(steps):
        lr_now = lr * (step + 1) / warm if step < warm else lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        lr_now = max(lr_now, lr * 0.02)
        for g in opt.param_groups:
            g["lr"] = lr_now
        x = corpus.batch(batch_docs, rng).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        seen += int((x[:, 1:] != PAD).sum())
        if step % 25 == 0 or step in eval_at:
            run = loss.item() if run is None else 0.7 * run + 0.3 * loss.item()
        if step in eval_at:
            ev = evaluate(model, corpus, eval_docs, device)
            res.history.append((seen, run, ev))
            if verbose:
                print(f"    step {step + 1:5d}/{steps}  tokens {seen / 1e6:6.2f}M  train {run:.3f}/tok  eval {ev:.3f} nats/word")
    res.seconds, res.tokens = time.time() - t0, seen
    return res
