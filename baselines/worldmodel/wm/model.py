"""NCPL-style forecaster (base LM + numeric-input MLP + scalar head) with packed query blocks.

``ScalingLawForecaster`` here has the same parameters and state-dict keys as NCPL's (src/model.py), so the released
NCPL checkpoints load into it. ``forward_packed`` runs one sequence per run: prefix + K query blocks, with a 4D
block mask (query block j attends to the prefix and to its own earlier tokens) and position ids that restart at the
prefix length for every block, which makes it exactly equal to K separate NCPL sequences.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class ScalingLawForecaster(nn.Module):
    def __init__(self, base_model_name, dtype=torch.float32, lora=None, grad_ckpt=False, attn="sdpa"):
        super().__init__()
        self.config = AutoConfig.from_pretrained(base_model_name)
        self.base = AutoModel.from_pretrained(base_model_name, torch_dtype=dtype, attn_implementation=attn)
        h = getattr(self.config, "hidden_size", None) or self.config.text_config.hidden_size
        self.num_mlp = nn.Sequential(nn.Linear(1, h * 2), nn.ReLU(), nn.Linear(h * 2, h))
        self.head = nn.Linear(h, 1)
        if grad_ckpt:
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.base.config.use_cache = False
        if lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora["r"], lora_alpha=lora.get("alpha", 2 * lora["r"]), lora_dropout=0.0,
                             target_modules=lora.get("targets", ["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
            self.base = get_peft_model(self.base, cfg)

    def embed(self, ids, is_num, vals):
        emb = self.base.get_input_embeddings()(ids)
        with torch.autocast("cuda", enabled=False):  # numbers stay fp32 (bf16 rounds e.g. frac 0.987 -> 0.988)
            num = self.num_mlp(vals.unsqueeze(-1).float())
        return torch.where(is_num.unsqueeze(-1), num, emb.to(num.dtype)).to(emb.dtype)

    def forward_packed(self, batch):
        x = self.embed(batch["ids"], batch["is_num"], batch["vals"])
        out = self.base(inputs_embeds=x, attention_mask=batch.get("mask"), position_ids=batch["pos"], use_cache=False,
                        return_dict=True)
        h = out.last_hidden_state
        hs = h[batch["rb"], batch["rt"]]  # (Q, hidden) at readout positions
        with torch.autocast("cuda", enabled=False):
            return self.head(hs.float()).squeeze(-1)


def load_ncpl_checkpoint(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    return missing


def collate_causal(items, device="cuda"):
    """Causal variant: prefix then query tokens, plain causal attention (a query also sees earlier queries, which
    carry only step fractions, never losses). No 4D mask, so long sequences use the fused SDPA kernels; a micro-batch
    without padding passes no mask at all (flash path)."""
    B = len(items)
    lens = [len(p[0]) + sum(len(q[0]) for q in qs) for p, qs, _ in items]
    L = max(lens)
    ids = torch.zeros(B, L, dtype=torch.long); isn = torch.zeros(B, L, dtype=torch.bool)
    vals = torch.zeros(B, L, dtype=torch.float32); am = torch.zeros(B, L, dtype=torch.long)
    rb, rt, tg = [], [], []
    for b, (p, qs, tgt) in enumerate(items):
        seq_i, seq_n, seq_v = list(p[0]), list(p[1]), list(p[2])
        for q in qs:
            seq_i += q[0]; seq_n += q[1]; seq_v += q[2]
            rb.append(b); rt.append(len(seq_i) - 1)
        n = len(seq_i)
        ids[b, :n] = torch.tensor(seq_i); isn[b, :n] = torch.tensor(seq_n, dtype=torch.bool)
        vals[b, :n] = torch.tensor(seq_v, dtype=torch.float32); am[b, :n] = 1
        if tgt is not None:
            tg.extend(tgt)
    batch = {"ids": ids, "is_num": isn, "vals": vals, "pos": torch.arange(L).unsqueeze(0).expand(B, L).contiguous(),
             "rb": torch.tensor(rb), "rt": torch.tensor(rt)}
    if min(lens) != L:
        batch["mask"] = am
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    batch["tg"] = torch.tensor(tg, dtype=torch.float32, device=device) if tg else None
    return batch


def collate(items, device="cuda"):
    """items: list of (prefix (ids, isnum, vals), [query blocks (ids, isnum, vals)], targets list or None).

    Returns tensors for forward_packed plus the readout targets. Query blocks of item b get positions
    p_b .. p_b + m - 1; mask[b, 0, i, k] is True iff k <= i in the same block or k is in the prefix (k < p_b) with
    k <= i. Padding tokens attend to themselves only.
    """
    B = len(items)
    lens = [len(p[0]) + sum(len(q[0]) for q in qs) for p, qs, _ in items]
    L = max(lens)
    ids = torch.zeros(B, L, dtype=torch.long)
    isn = torch.zeros(B, L, dtype=torch.bool)
    vals = torch.zeros(B, L, dtype=torch.float32)
    pos = torch.zeros(B, L, dtype=torch.long)
    blk = torch.full((B, L), -2, dtype=torch.long)  # -1 prefix, j >= 0 query block, -2 pad
    rb, rt, tg = [], [], []
    for b, (p, qs, tgt) in enumerate(items):
        n = len(p[0])
        ids[b, :n] = torch.tensor(p[0]); isn[b, :n] = torch.tensor(p[1], dtype=torch.bool)
        vals[b, :n] = torch.tensor(p[2], dtype=torch.float32); pos[b, :n] = torch.arange(n); blk[b, :n] = -1
        o = n
        for j, q in enumerate(qs):
            m = len(q[0])
            ids[b, o:o + m] = torch.tensor(q[0]); isn[b, o:o + m] = torch.tensor(q[1], dtype=torch.bool)
            vals[b, o:o + m] = torch.tensor(q[2], dtype=torch.float32)
            pos[b, o:o + m] = torch.arange(n, n + m); blk[b, o:o + m] = j
            rb.append(b); rt.append(o + m - 1)
            o += m
        if tgt is not None:
            tg.extend(tgt)
        if o < L:
            pos[b, o:] = torch.arange(o, L)
    i = torch.arange(L)
    causal = i.view(1, L, 1) >= i.view(1, 1, L)  # (1, L, L): key k <= query i
    bq, bk = blk.unsqueeze(2), blk.unsqueeze(1)
    allowed = causal & (((bk == -1) & (bq != -2)) | ((bq == bk) & (bq >= 0)))
    allowed |= torch.eye(L, dtype=torch.bool).unsqueeze(0)  # every row attends to itself (pads included)
    batch = {"ids": ids, "is_num": isn, "vals": vals, "pos": pos, "mask": allowed.unsqueeze(1),
             "rb": torch.tensor(rb), "rt": torch.tensor(rt)}
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    batch["tg"] = torch.tensor(tg, dtype=torch.float32, device=device) if tg else None
    return batch
