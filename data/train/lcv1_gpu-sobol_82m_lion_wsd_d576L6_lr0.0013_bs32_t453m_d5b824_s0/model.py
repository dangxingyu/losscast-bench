"""LossCast-Bench GPU fleet model (self-contained, pure PyTorch).

One decoder-only transformer whose JSON `model` fields select the variant:
  activation: swiglu | gelu | relu2      norm_type: rmsnorm | layernorm
  rope: true (rotary) | false (learned absolute positions)
  n_kv_heads: GQA groups (null = MHA)    tied_embeddings: bool
  qk_norm: bool (RMSNorm on q and k per head)
Initialization (exact): all Linear and Embedding weights ~ N(0, init_std) with
init_std = 0.02 by default; output projections of attention and MLP (`o_proj`,
`down_proj`) use init_std / sqrt(2 * n_layers) (GPT-2 residual scaling); norm
weights = 1, biases (LayerNorm only) = 0; lm_head (if untied) ~ N(0, init_std).
Pre-norm residual blocks, final norm, no biases in Linear layers.
`python model.py` runs a build / forward / NaN check.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def make_norm(kind, dim):
    if kind == "rmsnorm":
        return RMSNorm(dim)
    if kind == "layernorm":
        return nn.LayerNorm(dim, eps=1e-5)
    raise ValueError(kind)


def rope_cache(seq_len, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); rotate-half convention
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    cos = cos[None, None, : x.shape[2], :].to(x.dtype)
    sin = sin[None, None, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d_model"]
        self.n_heads = cfg["n_heads"]
        self.n_kv = cfg.get("n_kv_heads") or self.n_heads
        self.head_dim = cfg.get("head_dim") or d // self.n_heads
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.qk_norm = bool(cfg.get("qk_norm", False))
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, rope):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           enable_gqa=self.n_kv != self.n_heads)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, ff = cfg["d_model"], cfg["d_ff"]
        self.act = cfg["activation"]
        if self.act == "swiglu":
            self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        if self.act == "swiglu":
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        elif self.act == "gelu":
            h = F.gelu(self.up_proj(x), approximate="tanh")
        elif self.act == "relu2":
            h = F.relu(self.up_proj(x)).square()
        else:
            raise ValueError(self.act)
        return self.down_proj(h)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg["norm_type"], cfg["d_model"])
        self.attn = Attention(cfg)
        self.ln2 = make_norm(cfg["norm_type"], cfg["d_model"])
        self.mlp = MLP(cfg)

    def forward(self, x, rope):
        x = x + self.attn(self.ln1(x), rope)
        return x + self.mlp(self.ln2(x))


class Model(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.cfg = cfg = dict(config)
        d = cfg["d_model"]
        self.embed = nn.Embedding(cfg["vocab_size"], d)
        self.use_rope = bool(cfg.get("rope", True))
        if not self.use_rope:
            self.pos_embed = nn.Embedding(cfg["max_seq_len"], d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["n_layers"])])
        self.ln_f = make_norm(cfg["norm_type"], d)
        self.tied = bool(cfg.get("tied_embeddings", False))
        if not self.tied:
            self.lm_head = nn.Linear(d, cfg["vocab_size"], bias=False)
        self.init_std = float(cfg.get("init_std", 0.02))
        self.apply(self._init_weights)
        resid_std = self.init_std / math.sqrt(2 * cfg["n_layers"])
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)
        if self.use_rope:
            hd = cfg.get("head_dim") or d // cfg["n_heads"]
            cos, sin = rope_cache(cfg["max_seq_len"], hd, float(cfg.get("rope_theta", 10000.0)), "cpu")
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        x = self.embed(input_ids)
        rope = None
        if self.use_rope:
            rope = (self.rope_cos[:T], self.rope_sin[:T])
        else:
            x = x + self.pos_embed(torch.arange(T, device=input_ids.device))[None]
        for blk in self.blocks:
            x = blk(x, rope)
        x = self.ln_f(x)
        w = self.embed.weight if self.tied else self.lm_head.weight
        return F.linear(x, w)


def count_params(model, exclude_embeddings=False):
    n = sum(p.numel() for p in model.parameters())
    if exclude_embeddings:
        n -= model.embed.weight.numel()
        if not model.tied:
            n -= model.lm_head.weight.numel()
        if not model.use_rope:
            n -= model.pos_embed.weight.numel()
    return n


MODEL_CONFIG = {
    "arch": "transformer", "n_layers": 4, "d_model": 256, "n_heads": 4, "n_kv_heads": None,
    "head_dim": None, "d_ff": 682, "vocab_size": 50304, "activation": "swiglu",
    "norm_type": "rmsnorm", "rope": True, "rope_theta": 10000.0, "tied_embeddings": False,
    "qk_norm": False, "init_std": 0.02, "max_seq_len": 256,
}

if __name__ == "__main__":
    m = Model(MODEL_CONFIG)
    x = torch.randint(0, MODEL_CONFIG["vocab_size"], (2, 64))
    y = m(x)
    assert y.shape == (2, 64, MODEL_CONFIG["vocab_size"]) and torch.isfinite(y).all()
    print("ok params", count_params(m), "non-embedding", count_params(m, True))
