import itertools

import numpy as np
import pytest
import torch

from minillm.cli import main
from minillm.data import HMMLanguage, make_language
from minillm.experiments import fit_power_law, power_law
from minillm.model import GPT, GPTConfig, LoRALinear, apply_lora, apply_rope, rope_cache, trainable_params
from minillm.ngram import KneserNey
from minillm.tokenizer import BOS, BPE, corpus_word_counts
from minillm.train import Corpus, evaluate, train

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def lang():
    return make_language(0)


def test_language_is_a_valid_hmm(lang):
    assert np.allclose(lang.trans.sum(1), 1) and np.allclose(lang.emit.sum(1), 1) and np.isclose(lang.start.sum(), 1)
    docs = lang.sample(50, 30, np.random.default_rng(0))
    assert docs.shape == (50, 30) and docs.min() >= 0 and docs.max() < lang.vocab_size


def test_forward_algorithm_matches_brute_force():
    rng = np.random.default_rng(1)
    K, V = 3, 4
    t = rng.random((K, K)); t /= t.sum(1, keepdims=True)
    e = rng.random((K, V)); e /= e.sum(1, keepdims=True)
    s = rng.random(K); s /= s.sum()
    h = HMMLanguage([str(i) for i in range(V)], s, t, e, 1, K)
    doc = np.array([[0, 3, 1, 2]])
    brute = 0.0
    for path in itertools.product(range(K), repeat=4):
        p = s[path[0]] * e[path[0], doc[0, 0]]
        for i in range(1, 4):
            p *= t[path[i - 1], path[i]] * e[path[i], doc[0, i]]
        brute += p
    assert h.log_likelihood(doc)[0] == pytest.approx(np.log(brute))
    assert h.log_likelihood(doc, per_position=True).sum() == pytest.approx(np.log(brute))


def test_sampler_matches_the_model_statistics():
    rng = np.random.default_rng(2)
    t = np.array([[0.9, 0.1], [0.2, 0.8]]); e = np.array([[0.7, 0.3], [0.1, 0.9]]); s = np.array([0.5, 0.5])
    h = HMMLanguage(["a", "b"], s, t, e, 1, 2)
    docs = h.sample(20000, 2, rng)
    # p(w0 = b) = 0.5*0.3 + 0.5*0.9
    assert (docs[:, 0] == 1).mean() == pytest.approx(0.6, abs=0.015)


def test_bayes_loss_beats_unigram(lang):
    docs = lang.sample(300, 128, np.random.default_rng(3))
    bayes = -lang.log_likelihood(docs).mean() / 128
    p = np.bincount(docs.ravel(), minlength=lang.vocab_size) / docs.size
    unigram = -(p[p > 0] * np.log(p[p > 0])).sum()
    assert bayes < unigram - 1.0


def test_bpe_learns_frequent_pairs_and_round_trips():
    bpe = BPE.train({"low": 5, " low": 7, " lower": 2, " newest": 6, " widest": 3}, vocab_size=30)
    assert bpe.merges[0] in {(" ", "l"), ("l", "o"), ("o", "w"), ("e", "s"), ("s", "t")}
    text = "low lower newest widest low"
    assert bpe.decode(bpe.encode(text)) == text
    assert len(bpe.encode(text)) < len(text)  # it compresses


def test_vectorised_encoding_equals_reference(lang):
    docs = lang.sample(20, 40, np.random.default_rng(4))
    bpe = BPE.train(corpus_word_counts(lang.words, docs), 300)
    toks, lens = bpe.encode_docs(docs, bpe.word_tables(lang.words))
    for r in range(len(docs)):
        ref = bpe.encode(lang.text(docs[r]))
        assert toks[r, : lens[r]].tolist() == ref and toks[r, 0] == BOS


def test_model_is_causal_and_kv_cache_is_exact():
    torch.manual_seed(0)
    for pos in ("rope", "learned", "none"):
        m = GPT(GPTConfig(50, 32, 2, 2, max_len=64, pos=pos)).eval()
        x = torch.randint(2, 50, (2, 20))
        y = x.clone(); y[:, 15:] = 7
        with torch.no_grad():
            assert torch.allclose(m(x)[:, :15], m(y)[:, :15], atol=1e-5)
        a = m.generate(x[:, :5], 20, temperature=0.0, use_cache=True)
        b = m.generate(x[:, :5], 20, temperature=0.0, use_cache=False)
        assert torch.equal(a, b)


def test_rope_depends_only_on_relative_position():
    cos, sin = rope_cache(8, 64)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(i, j):
        return (apply_rope(q, cos[i:i + 1], sin[i:i + 1]) * apply_rope(k, cos[j:j + 1], sin[j:j + 1])).sum().item()

    assert score(10, 3) == pytest.approx(score(40, 33), abs=1e-5)
    assert score(10, 3) != pytest.approx(score(10, 9), abs=1e-3)


def test_lora_starts_at_base_and_trains_only_adapters():
    torch.manual_seed(0)
    m = GPT(GPTConfig(40, 32, 2, 2, max_len=32))
    x = torch.randint(2, 40, (2, 10))
    with torch.no_grad():
        before = m(x)
    total = sum(p.numel() for p in m.parameters())
    apply_lora(m, r=2)
    with torch.no_grad():
        assert torch.allclose(m(x), before, atol=1e-6)
    lora = [mod for mod in m.modules() if isinstance(mod, LoRALinear)]
    assert len(lora) == 2 * 7 and trainable_params(m) == sum(p.numel() for l in lora for p in (l.A, l.B))
    assert trainable_params(m) < 0.25 * total
    l0 = lora[0]
    with torch.no_grad():
        l0.B.normal_()
        z = torch.randn(3, l0.base.in_features)
        assert torch.allclose(l0(z), z @ l0.merged_weight().T, atol=1e-5)


def test_kneser_ney_is_a_distribution(lang):
    docs = lang.sample(200, 64, np.random.default_rng(5))
    kn = KneserNey(3).fit(docs, lang.vocab_size)
    ctx = tuple(docs[0, 10:12].tolist())
    assert sum(kn.prob(ctx, w) for w in range(lang.vocab_size)) == pytest.approx(1.0, abs=1e-6)


def test_power_law_fit_recovers_parameters():
    N = np.array([1e5, 3e5, 1e6, 3e6, 1e7])
    p = fit_power_law(N, power_law(N, 4.3, 0.08, 0.6))
    assert p["E"] == pytest.approx(4.3, abs=1e-3) and p["alpha"] == pytest.approx(0.6, abs=1e-2)


def test_short_training_learns_the_language(lang):
    corpus = Corpus.build(lang, 200, n_words=32, bpe_docs=500)
    test = lang.sample(64, 32, np.random.default_rng(6))
    m = GPT(GPTConfig(len(corpus.bpe), 32, 1, 2, max_len=256))
    before = evaluate(m, corpus, test, CPU)
    r = train(m, corpus, 2e5, CPU, batch_docs=32, lr=1e-2, eval_docs=test, n_evals=2)
    after = r.history[-1][2]
    assert after < before - 3  # from ~13.7 nats/word (uniform over tokens) to ~10 within 200k tokens on CPU


def test_cli_quick(tmp_path):
    assert main(["all", "--quick", "--device", "cpu", "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists()
