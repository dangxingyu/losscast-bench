"""LossCast-Bench v1, family A-MARIN (TPU fleet): faithful self-contained PyTorch rewrite of the model that ran.

code_kind: "rewrite". The run itself used Levanter `LlamaConfig` (JAX, marin-community/marin, commit in config.json
`code_commit`) built by fleet/tpu/lc_train.py. This file reproduces its architecture and initialization:

- Llama decoder, pre-norm RMSNorm (eps 1e-5, learnable weight init 1), no biases anywhere.
- Multi-head attention (n_kv_heads = n_heads), head_dim = d_model / n_heads = 64, causal, RoPE theta 10000 on the
  full head dim (Levanter DefaultRotaryEmbeddingsConfig, rotate-half convention), softmax scale 1/sqrt(head_dim).
- SwiGLU MLP: down(silu(gate(x)) * up(x)), intermediate = 4 * d_model.
- Untied input embedding and lm_head; final RMSNorm before lm_head. Vocab 128256 (Llama-3 tokenizer).
- Init (haliax defaults): every Linear weight ~ truncated_normal(-3, 3) * 1/sqrt(fan_in) (incl. lm_head);
  embedding ~ truncated_normal(-3, 3) * 1 (unit std). Hence step-0 loss ~ ln(128256) + 0.5 ~ 12.26.
- Training: bf16 compute, fp32 params (jmp "p=f32,c=bfloat16"), gradient checkpointing (no effect on math),
  no z-loss, sequences of 4096 tokens packed across documents with cross-document attention blocked.

Use: `Model(MODEL_CONFIG)`; MODEL_CONFIG is filled per run by the assembler from config.json.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_CONFIG = dict(vocab_size=128256, d_model=1024, n_layers=12, n_heads=16, d_ff=4096, max_seq_len=4096,
                    rope_theta=10000.0, norm_eps=1e-5)


def trunc_normal_(w, std):
    nn.init.trunc_normal_(w, mean=0.0, std=1.0, a=-3.0, b=3.0)
    with torch.no_grad():
        w.mul_(std)
    return w


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def linear(fan_in, fan_out):
    lin = nn.Linear(fan_in, fan_out, bias=False)
    trunc_normal_(lin.weight, 1.0 / math.sqrt(fan_in))
    return lin


def rope_cache(seq_len, head_dim, theta, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)  # (T, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # rotate-half layout
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):  # x: (B, H, T, hd)
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * cos + rot * sin


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.hd = n_heads, d_model // n_heads
        self.q_proj, self.k_proj = linear(d_model, d_model), linear(d_model, d_model)
        self.v_proj, self.o_proj = linear(d_model, d_model), linear(d_model, d_model)

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, D = x.shape
        q, k, v = (p(x).view(B, T, self.n_heads, self.hd).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # (B, 1, T, T) boolean: causal and same-document (packed sequences)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = linear(d_model, d_ff), linear(d_model, d_ff), linear(d_ff, d_model)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c["d_model"], c["norm_eps"])
        self.self_attn = Attention(c["d_model"], c["n_heads"])
        self.post_attention_layernorm = RMSNorm(c["d_model"], c["norm_eps"])
        self.mlp = MLP(c["d_model"], c["d_ff"])

    def forward(self, x, cos, sin, attn_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        c = {**MODEL_CONFIG, **(config or {})}
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["d_model"])
        self.layers = nn.ModuleList(Block(c) for _ in range(c["n_layers"]))
        self.norm = RMSNorm(c["d_model"], c["norm_eps"])
        self.lm_head = linear(c["d_model"], c["vocab_size"])
        cos, sin = rope_cache(c["max_seq_len"], c["d_model"] // c["n_heads"], c["rope_theta"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        """haliax defaults: Linear ~ trunc_normal(-3, 3) / sqrt(fan_in); Embedding ~ trunc_normal(-3, 3) (std 1);
        RMSNorm weights 1."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, 1.0 / math.sqrt(m.in_features))
            elif isinstance(m, nn.Embedding):
                trunc_normal_(m.weight, 1.0)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def forward(self, idx, targets=None, attn_mask=None):
        x = self.embed_tokens(idx)
        for blk in self.layers:
            x = blk(x, self.cos, self.sin, attn_mask)
        logits = self.lm_head(self.norm(x)).float()
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)


def n_params(c=None):
    c = {**MODEL_CONFIG, **(c or {})}
    d, f, L, V = c["d_model"], c["d_ff"], c["n_layers"], c["vocab_size"]
    nonembed = L * (4 * d * d + 3 * d * f + 2 * d) + d
    return {"n_params": nonembed + 2 * V * d, "n_params_nonembed": nonembed}


if __name__ == "__main__":
    print(n_params({"d_model": 512, "d_ff": 2048, "n_heads": 8}))  # 130M: 265,585,152 total (matches Marin W&B)
