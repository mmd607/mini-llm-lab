"""mini-llm-lab command line.

  minillm all        run every experiment (scaling, positions, tokenizer, finetune, kv-cache) + figure
  minillm scaling    model-size sweep with a power-law fit against the exact Bayes-optimal loss
  minillm sample     train a small model and print generated text
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import experiments as ex


def _device(name):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [round(float(v), 5) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def plot(res: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    sc = res.get("scaling")
    if sc:
        ax = axes[0, 0]
        N = np.array([r["params"] for r in sc["rows"]])
        L = np.array([r["nats_per_word"] for r in sc["rows"]])
        ax.plot(N, L, "o", color="#2563eb", label="GPT (measured)")
        grid = np.logspace(np.log10(N.min() * 0.7), np.log10(N.max() * 30), 100)
        f = sc["fit"]
        ax.plot(grid, ex.power_law(grid, f["E"], f["A"], f["alpha"]), "-", color="#2563eb", alpha=0.6,
                label=f"fit  E + A·N^-{f['alpha']:.2f},  E = {f['E']:.3f}")
        ax.axhline(sc["ref"]["bayes"], color="k", ls="--", label=f"Bayes-optimal {sc['ref']['bayes']:.3f}")
        ax.axhline(sc["ref"]["kn3"], color="#dc2626", ls=":", label=f"Kneser-Ney trigram {sc['ref']['kn3']:.3f}")
        ax.set_xscale("log")
        ax.set(xlabel="non-embedding parameters", ylabel="test loss (nats / word)", title="Scaling with model size")
        ax.legend(fontsize=8)
        ax = axes[0, 1]
        for name, hist in sc["curves"].items():
            h = np.array(hist)
            ax.plot(h[1:, 0] / 1e6, h[1:, 2], label=name)
        ax.axhline(sc["ref"]["bayes"], color="k", ls="--")
        ax.set(xlabel="training tokens (M)", ylabel="test loss (nats / word)", title="Learning curves", ylim=(sc["ref"]["bayes"] - 0.05, sc["ref"]["bayes"] + 0.8))
        ax.legend(fontsize=8, ncol=2)
        ax = axes[0, 2]
        pp = sc["per_position"]
        k = 4
        sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
        ax.plot(sm(pp["kn3"]), color="#dc2626", label="Kneser-Ney trigram")
        ax.plot(sm(pp["gpt"]), color="#2563eb", label=f"GPT ({sc['rows'][-1]['model']})")
        ax.plot(sm(pp["bayes"]), color="k", ls="--", label="Bayes-optimal")
        ax.set(xlabel="word position in document", ylabel="loss at that position (nats)", title="Using long context (topic inference)")
        ax.legend(fontsize=8)
    po = res.get("positions")
    if po:
        ax = axes[1, 0]
        k = 8
        sm = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
        for name, c in (("rope", "#2563eb"), ("learned", "#dc2626"), ("none", "#16a34a")):
            ax.plot(sm(np.array(po[name]["per_position"])), color=c, label={"none": "NoPE"}.get(name, name))
        ax.plot(sm(np.array(po["bayes"]["per_position"])), "k--", label="Bayes-optimal")
        ax.axvline(128, color="grey", lw=0.8)
        ax.text(131, ax.get_ylim()[1] * 0.98 if ax.get_ylim()[1] < 9 else 6, "longer than training", fontsize=8, va="top")
        ax.set(xlabel="word position", ylabel="nats", title="Length extrapolation (trained on 128 words)", ylim=(3.8, 6.5))
        ax.legend(fontsize=8)
    tk = res.get("tokenizer")
    if tk:
        ax = axes[1, 1]
        v = [r["vocab"] for r in tk]
        ax.plot(v, [r["nats_per_word"] for r in tk], "o-", color="#2563eb", label="loss (nats/word)")
        ax.set_xscale("log")
        ax.set(xlabel="BPE vocabulary size", ylabel="nats / word", title="Tokenizer vocabulary (same words of data)")
        ax2 = ax.twinx()
        ax2.plot(v, [r["tokens_per_word"] for r in tk], "s--", color="#f59e0b", label="tokens per word")
        ax2.set_ylabel("tokens per word")
        ax.legend(loc="upper center", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    ft = res.get("finetune")
    if ft:
        ax = axes[1, 2]
        rows = ft["rows"]
        for r in rows:
            ax.scatter(max(r["trainable"], 1), r["loss_B"], s=40)
            ax.annotate(r["method"], (max(r["trainable"], 1), r["loss_B"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax.axhline(ft["ref"]["bayes_B"], color="k", ls="--", label="Bayes-optimal (domain B)")
        ax.set_xscale("log")
        ax.set(xlabel="trainable parameters", ylabel="domain-B test loss (nats/word)", title="Adapting to a new domain")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / "benchmark.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="minillm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_all = sub.add_parser("all")
    a_all.add_argument("--tokens", type=float, default=40e6, help="training tokens per scaling model")
    a_all.add_argument("--sizes", default="xs,s,m,l,xl,xxl")
    a_all.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    a_sc = sub.add_parser("scaling")
    a_sc.add_argument("--tokens", type=float, default=40e6)
    a_sc.add_argument("--sizes", default="xs,s,m,l,xl,xxl")
    a_sa = sub.add_parser("sample")
    a_sa.add_argument("--tokens", type=float, default=10e6)
    a_sa.add_argument("--size", default="m")
    a_sa.add_argument("--temperature", type=float, default=1.0)
    for p in (a_all, a_sc, a_sa):
        p.add_argument("--device", default=None)
        p.add_argument("--out", type=Path, default=Path("outputs"))
        p.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    dev = _device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "sample":
        from .model import GPTConfig
        from .train import train

        lang, test, corpus = ex.setup()
        d, L, h, lr = ex.SIZES[a.size]
        r = train(GPTConfig(len(corpus.bpe), d, L, h, max_len=512), corpus, a.tokens, dev, batch_docs=64, lr=lr,
                  eval_docs=test, n_evals=2)
        print(f"test loss {r.history[-1][2]:.3f} nats/word (Bayes-optimal {ex.bayes(lang, test):.3f})\n")
        g = torch.Generator(device=dev).manual_seed(0)
        out = r.model.generate(torch.ones(3, 1, dtype=torch.long, device=dev), 90, a.temperature, generator=g)
        for row in out.tolist():
            print("  " + corpus.bpe.decode(row) + "\n")
        print("real text from the language:\n  " + lang.text(test[0][:60]))
        return 0

    res = {}
    if a.cmd == "scaling" or a.cmd == "all":
        sizes = a.sizes.split(",")
        tokens = a.tokens
        if a.cmd == "all" and a.quick:
            sizes, tokens = ["xs", "s"], 3e5
        print(f"== scaling ({tokens / 1e6:.0f}M tokens per model)")
        res["scaling"] = ex.scaling(sizes, tokens, dev, kn_words=50_000 if tokens < 1e6 else 2_000_000)
        f = res["scaling"]["fit"]
        print(f"  power-law fit: E = {f['E']:.4f}, alpha = {f['alpha']:.3f};  Bayes-optimal = {res['scaling']['ref']['bayes']:.4f};"
              f"  KN trigram = {res['scaling']['ref']['kn3']:.4f};  unigram = {res['scaling']['ref']['unigram']:.4f}")
    if a.cmd == "all":
        q = a.quick
        print("== position encodings")
        res["positions"] = ex.positions(3e5 if q else 20e6, dev)
        print("== tokenizer vocabulary")
        res["tokenizer"] = ex.tokenizer_study((64, 256) if q else (64, 256, 1024, 3072), 3e5 if q else 20e6, dev)
        print("== fine-tuning under domain shift")
        res["finetune"] = ex.finetune(3e5 if q else 40e6, 20_000 if q else 200_000, (1, 4) if q else (1, 4, 16), dev,
                                      size="s" if q else "xl", steps_epochs=1 if q else 6)
        print("== KV cache")
        from .model import GPT, GPTConfig

        d, L, h, _ = ex.SIZES["s" if q else "xl"]
        m = GPT(GPTConfig(1024, d, L, h, max_len=512)).to(dev)
        res["kv_cache"] = ex.kv_cache_benchmark(m, dev, (16, 32) if q else (64, 128, 256, 448))
        for r in res["kv_cache"]:
            print(f"  {r['new_tokens']:4d} new tokens: {r['with_cache_s']:.2f}s with cache, {r['without_cache_s']:.2f}s without  ({r['speedup']:.1f}x)")
    (a.out / "results.json").write_text(json.dumps(_jsonable(res), indent=1))
    if not a.no_plot:
        print(f"Plot: {plot(res, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
