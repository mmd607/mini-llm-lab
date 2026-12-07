"""A small modern GPT, from scratch: RMSNorm, rotary position embeddings, SwiGLU, weight tying, a KV cache.

`pos` selects the position encoding for the ablation: "rope", "learned" (absolute) or "none" (NoPE: causal
masking alone carries order information).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    max_len: int = 512
    pos: str = "rope"          # rope | learned | none
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(head_dim: int, max_len: int, base: float = 10000.0, device=None):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(max_len, device=device).float(), inv)  # (T, hd/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, hd); rotate consecutive pairs of channels by position-dependent angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.h, self.hd = cfg.n_head, cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = cfg.pos == "rope"
        self.dropout = cfg.dropout

    def forward(self, x, cos=None, sin=None, cache=None, start: int = 0):
        B, T, D = x.shape
        q, k, v = (w(x).view(B, T, self.h, self.hd).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        if self.rope:
            q, k = apply_rope(q, cos[start:start + T], sin[start:start + T]), apply_rope(k, cos[start:start + T], sin[start:start + T])
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        # With a cache, new queries attend to every cached key (all are in their past).
        causal = cache is None or T > 1
        if cache is not None and T > 1 and start > 0:
            raise ValueError("multi-token steps are only supported for the prompt (start == 0)")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=self.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = int(8 * d / 3 + 63) // 64 * 64
        self.w1, self.w3 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.d_model), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg.d_model), SwiGLU(cfg.d_model)

    def forward(self, x, cos, sin, cache=None, start=0):
        x = x + self.attn(self.n1(x), cos, sin, cache, start)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        cos, sin = rope_cache(cfg.d_model // cfg.n_head, cfg.max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():  # GPT-2 style scaled init of residual projections
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, caches=None, start: int = 0):
        B, T = idx.shape
        if start + T > self.cfg.max_len:
            raise ValueError(f"sequence length {start + T} exceeds max_len {self.cfg.max_len}")
        x = self.tok(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(start, start + T, device=idx.device))[None]
        for i, b in enumerate(self.blocks):
            x = b(x, self.cos, self.sin, None if caches is None else caches[i], start)
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, idx, n_new: int, temperature: float = 1.0, use_cache: bool = True, generator=None):
        """Sample n_new tokens (greedy when temperature == 0)."""
        self.eval()
        caches = [dict() for _ in self.blocks] if use_cache else None
        out = idx
        logits = self(idx, caches, 0)[:, -1]
        for _ in range(n_new):
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
            out = torch.cat([out, nxt], 1)
            if out.shape[1] >= self.cfg.max_len:
                break
            if use_cache:
                logits = self(nxt, caches, out.shape[1] - 1)[:, -1]
            else:
                logits = self(out)[:, -1]
        return out


# ---------------- LoRA ----------------
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen, A random, B zero (so training starts from the base model)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float | None = None):
        super().__init__()
        self.base, self.r = base, r
        self.scale = (alpha if alpha is not None else 2 * r) / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        base.weight.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged_weight(self):
        return self.base.weight + self.scale * self.B @ self.A


def apply_lora(model: GPT, r: int, targets=("wq", "wk", "wv", "wo", "w1", "w2", "w3")) -> GPT:
    """Freeze the model and insert LoRA adapters into the named linear layers. Returns the model."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        for parent in (blk.attn, blk.mlp):
            for name in targets:
                if hasattr(parent, name) and isinstance(getattr(parent, name), nn.Linear):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r))
    return model


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
