"""The five experiments. Every loss is in nats per WORD on held-out documents, so numbers are comparable
across tokenizers and with the exact Bayes-optimal loss of the generating HMM."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from scipy.optimize import curve_fit

from .data import make_language
from .model import GPT, GPTConfig, apply_lora, trainable_params
from .ngram import KneserNey
from .train import Corpus, evaluate, train

SIZES = {  # name: (d_model, n_layer, n_head, lr)
    "xs": (32, 1, 2, 8e-3),
    "s": (64, 2, 2, 6e-3),
    "m": (128, 3, 2, 4e-3),
    "l": (192, 4, 3, 3e-3),
    "xl": (256, 6, 4, 2e-3),
    "xxl": (384, 8, 6, 1.5e-3),
}


def setup(seed: int = 0, n_test: int = 1000, vocab: int = 1024):
    lang = make_language(seed)
    test = lang.sample(n_test, 128, np.random.default_rng(seed + 123))
    return lang, test, Corpus.build(lang, vocab, seed=seed)


def bayes(lang, docs, per_position=False):
    ll = lang.log_likelihood(docs, per_position=per_position)
    return -ll.mean(0) if per_position else float(-ll.mean() / docs.shape[1])


def power_law(N, E, A, alpha):
    return E + A * (N / 1e6) ** (-alpha)


def fit_power_law(N, L):
    p, _ = curve_fit(power_law, np.asarray(N, float), np.asarray(L, float), p0=(min(L) - 0.05, 0.1, 0.5),
                     bounds=([0, 0, 0.01], [20, 50, 3]), maxfev=20000)
    return dict(E=float(p[0]), A=float(p[1]), alpha=float(p[2]))


# ---------------------------------------------------------------- 1. scaling
def scaling(sizes=("xs", "s", "m", "l", "xl", "xxl"), tokens=40e6, device=None, seed=0, kn_words=2_000_000, verbose=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang, test, corpus = setup(seed)
    rows, curves, best = [], {}, None
    for name in sizes:
        d, L, h, lr = SIZES[name]
        r = train(GPTConfig(len(corpus.bpe), d, L, h, max_len=512), corpus, tokens, device, batch_docs=64, lr=lr,
                  eval_docs=test, n_evals=10, seed=seed)
        loss = r.history[-1][2]
        rows.append(dict(model=name, d_model=d, layers=L, params=r.model.n_params(), nats_per_word=loss,
                         seconds=r.seconds))
        curves[name] = r.history
        best = r.model
        if verbose:
            print(f"  {name:4s} {r.model.n_params() / 1e6:6.2f}M params  {loss:.4f} nats/word  ({r.seconds:.0f}s)")
    fit = fit_power_law([r["params"] for r in rows], [r["nats_per_word"] for r in rows])
    kn = KneserNey(3).fit(lang.sample(kn_words // 128, 128, np.random.default_rng(seed + 7)), lang.vocab_size)
    per_pos = dict(bayes=bayes(lang, test, True), kn3=-kn.log_likelihood(test[:300], per_position=True).mean(0),
                   gpt=evaluate(best, corpus, test, device, per_position=True))
    p = np.bincount(test.ravel(), minlength=lang.vocab_size) / test.size
    ref = dict(bayes=bayes(lang, test), kn3=float(per_pos["kn3"].mean()), unigram=float(-(p[p > 0] * np.log(p[p > 0])).sum()))
    return dict(rows=rows, fit=fit, ref=ref, curves=curves, per_position=per_pos, tokens=tokens)


# ---------------------------------------------------------------- 2. position encodings + length extrapolation
def positions(tokens=20e6, device=None, seed=0, size="m", verbose=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang, test, corpus = setup(seed)
    long_test = lang.sample(400, 256, np.random.default_rng(seed + 321))      # twice the training length
    d, L, h, lr = SIZES[size]
    out = {}
    for pos in ("rope", "learned", "none"):
        r = train(GPTConfig(len(corpus.bpe), d, L, h, max_len=1024, pos=pos), corpus, tokens, device, batch_docs=64,
                  lr=lr, eval_docs=test, n_evals=2, seed=seed)
        long_corpus = Corpus(lang, corpus.bpe, 256)
        pp = evaluate(r.model, long_corpus, long_test, device, per_position=True)
        out[pos] = dict(in_length=r.history[-1][2], first_half=float(pp[:128].mean()), second_half=float(pp[128:].mean()),
                        per_position=pp)
        if verbose:
            print(f"  {pos:8s} trained length {out[pos]['in_length']:.4f}   words 1-128 {out[pos]['first_half']:.4f}   "
                  f"words 129-256 (unseen lengths) {out[pos]['second_half']:.4f}")
    bp = bayes(lang, long_test, True)
    out["bayes"] = dict(first_half=float(bp[:128].mean()), second_half=float(bp[128:].mean()), per_position=bp)
    return out


# ---------------------------------------------------------------- 3. tokenizer vocabulary
def tokenizer_study(vocabs=(64, 256, 1024, 3072), tokens_per_run=20e6, device=None, seed=0, size="m", verbose=True):
    """Same model, same number of training *words*: does a bigger vocabulary help?"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang = make_language(seed)
    test = lang.sample(1000, 128, np.random.default_rng(seed + 123))
    d, L, h, lr = SIZES[size]
    rows = []
    for v in vocabs:
        t0 = time.time()
        corpus = Corpus.build(lang, v, seed=seed)
        bpe_s = time.time() - t0
        tpw = corpus.tokens_per_word(test)
        words = tokens_per_run / 1.7                       # fixed number of WORDS for every tokenizer
        r = train(GPTConfig(len(corpus.bpe), d, L, h, max_len=1024), corpus, words * tpw, device, batch_docs=64, lr=lr,
                  eval_docs=test, n_evals=2, seed=seed)
        rows.append(dict(vocab=len(corpus.bpe), tokens_per_word=tpw, nats_per_word=r.history[-1][2],
                         params_total=r.model.n_params(False), train_seconds=r.seconds, bpe_seconds=bpe_s))
        if verbose:
            print(f"  vocab {len(corpus.bpe):5d}: {tpw:.2f} tokens/word  {rows[-1]['nats_per_word']:.4f} nats/word  ({r.seconds:.0f}s)")
    return rows


# ---------------------------------------------------------------- 4. LoRA under domain shift
def finetune(pre_tokens=40e6, ft_words=200_000, ranks=(1, 4, 16), device=None, seed=0, size="xl", steps_epochs=6,
             verbose=True):
    """Pre-train on domain A; adapt to domain B (same words and grammar, NEW topics) with a small budget."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang_a, test_a, corpus_a = setup(seed)
    lang_b = make_language(seed + 1000, base=lang_a)
    test_b = lang_b.sample(1000, 128, np.random.default_rng(seed + 456))
    corpus_b = Corpus(lang_b, corpus_a.bpe, 128)
    d, L, h, lr = SIZES[size]
    base = train(GPTConfig(len(corpus_a.bpe), d, L, h, max_len=512), corpus_a, pre_tokens, device, batch_docs=64, lr=lr,
                 eval_docs=test_a, n_evals=2, seed=seed).model

    # a FIXED small fine-tuning set, revisited for several epochs (the realistic low-data regime)
    ft_docs = lang_b.sample(ft_words // 128, 128, np.random.default_rng(seed + 789))
    ft_tokens = corpus_b.encode(ft_docs)

    class FixedSet(Corpus):
        def batch(self, n_docs, rng, chunk=0):
            idx = rng.integers(0, len(ft_tokens), n_docs)
            x = ft_tokens[idx]
            x = x[:, : int((x != 0).sum(1).max())]
            return torch.from_numpy(x.astype(np.int64))

    fixed = FixedSet(lang_b, corpus_a.bpe, 128)
    n_tok = steps_epochs * float((ft_tokens != 0).sum())
    rows = [dict(method="no fine-tuning", trainable=0, loss_B=evaluate(base, corpus_b, test_b, device),
                 loss_A=evaluate(base, corpus_a, test_a, device))]

    def run(name, model, lr_ft, params=None):
        r = train(model, fixed, n_tok, device, batch_docs=16, lr=lr_ft, eval_docs=None, seed=seed, params=params, warmup_frac=0.1)
        rows.append(dict(method=name, trainable=trainable_params(r.model), loss_B=evaluate(r.model, corpus_b, test_b, device),
                         loss_A=evaluate(r.model, corpus_a, test_a, device), seconds=r.seconds))
        if verbose:
            print(f"  {name:18s} trainable {rows[-1]['trainable']:>9,d}  domain B {rows[-1]['loss_B']:.4f}  domain A {rows[-1]['loss_A']:.4f}")

    if verbose:
        print(f"  {'no fine-tuning':18s} trainable {0:>9,d}  domain B {rows[0]['loss_B']:.4f}  domain A {rows[0]['loss_A']:.4f}")
    run("full fine-tuning", copy.deepcopy(base), lr * 0.3)
    for r_ in ranks:
        m = apply_lora(copy.deepcopy(base), r_)
        run(f"LoRA r={r_}", m, 2e-3)
    m = copy.deepcopy(base)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.blocks[-1].parameters():
        p.requires_grad_(True)
    run("last block only", m, lr * 0.3)
    ref = dict(bayes_A=bayes(lang_a, test_a), bayes_B=bayes(lang_b, test_b), ft_words=ft_words)
    return dict(rows=rows, ref=ref)


# ---------------------------------------------------------------- 5. KV cache
@torch.no_grad()
def kv_cache_benchmark(model: GPT, device, n_new=(64, 128, 256, 448), batch=8):
    model.eval()
    prompt = torch.ones(batch, 1, dtype=torch.long, device=device)
    rows = []
    for n in n_new:
        times = {}
        for cache in (True, False):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            model.generate(prompt, n, temperature=0.0, use_cache=cache)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times[cache] = time.time() - t
        rows.append(dict(new_tokens=n, with_cache_s=times[True], without_cache_s=times[False],
                         speedup=times[False] / times[True]))
    return rows
