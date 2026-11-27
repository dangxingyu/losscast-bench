"""Design of the gpu-sobol family (public, DATA_FLEET section 4): a broad space-filling design for throughput.

Pipeline: fleet/gpu (train.py), GPT-NeoX-20B tokenizer, DCLM-baseline-1.0 training stream with a FIXED pool of
the first 2^33 tokens (data.train_pool_tokens; every run is < 1 epoch of it), primary eval dclm_heldout (2^21
tokens), secondary c4_en (2^21 tokens), seq_len 1024, Llama-style model (RMSNorm, SwiGLU with
d_ff = 8/3 d rounded to 64, RoPE theta 1e4, untied embeddings, head_dim 64, init std 0.02).

Box (11-D scrambled Sobol, scipy.stats.qmc.Sobol(d=11, scramble=True, seed=SOBOL_SEED), points in index order):
  u0 size        total params N log-uniform in [12M, 200M] (untied 50304-vocab embeddings: 12M ~ the smallest
                 d=128 model; 90% of the mass below 150M)
  u1 aspect      d_model / n_layers log-uniform in [16, 128]; (d, L) = the shape (d multiple of 64, L in 2..40)
                 minimising (ln N(d,L) - ln N)^2 + 0.3 (ln(d/L) - ln aspect)^2
  u2 lr          lr = m_opt * lr_ref(N, D) * 2^(-3 + 5 u2)  (1/8x .. 4x), lr_ref = 1.79 N^-0.713 D^0.307
                 (StepLaw AdamW fit), m_opt = 1 (adamw, nadamw, cautious, mars), 1.5 (muon), 0.2 (lion)
  u3 wd          0 if u3 < 0.15, else log-uniform in [0.01, 0.3]
  u4 batch       log2(batch_tokens) uniform in [14, 19], rounded, clamped so that total_steps >= 256
  u5 warmup      warmup fraction log-uniform in [0.005, 0.2] of total steps
  u6 schedule    cosine | linear | wsd (linear cooldown) | constant  (equal bins)
  u7 optimizer   adamw (2 bins) | nadamw | cautious | lion | mars | muon  (the optimizers of the train/val data;
                 the B-OPT-gpu hidden optimizers are excluded on purpose)
  u8 tokens      D = r * 20 N, r log-uniform in [0.25, 2] (0.25x - 2x Chinchilla); D rounded to the eval grid
  u9 cooldown    wsd cooldown fraction uniform in [0.1, 0.4]
  u10 final lr   final_lr_ratio = 0 if u10 < 1/3 else log-uniform in [0.01, 0.1]  (constant: 1)
Fixed: AdamW-family betas (0.9, 0.95), eps 1e-8, grad clip 1.0; muon momentum 0.95 (adam_lr = lr for the
non-matrix groups); lion betas (0.9, 0.99).
Eval grid: eval_every_tokens = 2^k with D / 2^k in [20, 40) (so runs share eval points), D a multiple of it.
Seeds: config index i % 4 == 0 -> seeds 0 and 1 (25% of configs, the noise floor); otherwise seed 0.
"""
import json
import math
import os
import sys

import numpy as np

from fleet import VOCAB, make_spec, write_queue

FAMILY = "gpu-sobol"
SOBOL_SEED = 20261126
POOL = 2 ** 33
SEQ = 1024
OPTS = ["adamw", "adamw", "nadamw", "cautious", "lion", "mars", "muon"]
M_OPT = {"adamw": 1.0, "nadamw": 1.0, "cautious": 1.0, "mars": 1.0, "muon": 1.5, "lion": 0.2}
SCHEDS = ["cosine", "linear", "wsd", "constant"]


def ff_of(d):
    return int(round(8 * d / 3 / 64)) * 64


def n_total(d, L):
    ff = ff_of(d)
    return 2 * VOCAB * d + L * (4 * d * d + 3 * d * ff + 2 * d) + d


def n_flop(d, L):  # parameters that cost matmul FLOPs per token (blocks + lm_head)
    return n_total(d, L) - VOCAB * d


def shape_for(N, aspect):
    best = None
    for d in range(128, 1600, 64):
        for L in range(2, 41):
            c = (math.log(n_total(d, L)) - math.log(N)) ** 2 + 0.3 * (math.log(d / L) - math.log(aspect)) ** 2
            if best is None or c < best[0]:
                best = (c, d, L)
    return best[1], best[2]


def build(n_points):
    from scipy.stats import qmc
    U = qmc.Sobol(d=11, scramble=True, seed=SOBOL_SEED).random(n_points)
    specs, configs = [], []
    for i, u in enumerate(U):
        N = math.exp(math.log(12e6) + u[0] * (math.log(200e6) - math.log(12e6)))
        aspect = math.exp(math.log(16) + u[1] * (math.log(128) - math.log(16)))
        d, L = shape_for(N, aspect)
        Nt = n_total(d, L)
        opt = OPTS[min(6, int(u[7] * 7))]
        sched = SCHEDS[min(3, int(u[6] * 4))]
        r = 2 ** (-2 + 3 * u[8])
        D0 = r * 20 * Nt
        k = int(math.floor(math.log2(D0 / 20)))
        ev = 2 ** k
        D = max(20, int(round(D0 / ev))) * ev
        D = min(D, (POOL // ev) * ev)
        bt = 2 ** int(round(14 + 5 * u[4]))
        while D // bt < 256 and bt > 2 ** 13:
            bt //= 2
        bt = min(bt, ev)
        T = D // bt
        lr_ref = 1.79 * Nt ** -0.713 * D ** 0.307
        lr = float(f"{M_OPT[opt] * lr_ref * 2 ** (-3 + 5 * u[2]):.3g}")
        wd = 0.0 if u[3] < 0.15 else float(f"{math.exp(math.log(0.01) + (u[3] - 0.15) / 0.85 * math.log(30)):.3g}")
        wf = math.exp(math.log(0.005) + u[5] * math.log(40))
        warm = max(1, int(round(wf * T)))
        cool = 0.1 + 0.3 * u[9]
        fr = 0.0 if u[10] < 1 / 3 else float(f"{10 ** (-2 + (u[10] - 1 / 3) * 1.5):.3g}")
        if sched == "constant":
            fr = 1.0
        b1, b2 = (0.9, 0.99) if opt == "lion" else (0.9, 0.95)
        extra = {"muon_momentum": 0.95} if opt == "muon" else {}
        h = d // 64
        seeds = [0, 1] if i % 4 == 0 else [0]
        size = f"{Nt / 1e6:.0f}m"
        short = f"{opt}_{sched}_d{d}L{L}_lr{lr:.3g}_bs{bt // SEQ}_t{D / 1e6:.0f}m"
        for sd in seeds:
            s = make_spec(FAMILY, None, opt=opt, lr=lr, wd=wd, beta1=b1, beta2=b2, eps=1e-8, grad_clip=1.0,
                          batch_tokens=bt, seq_len=SEQ, tokens=D, sched=sched, warmup_steps=warm,
                          final_lr_ratio=fr, cooldown_frac=cool, seed=sd, extra_opt=extra, split="public",
                          micro_tokens=2 ** 16 if Nt < 80e6 else 2 ** 15, eval_every_tokens=ev,
                          size_label=size, short=short, dims=(L, d, h, ff_of(d)), train_pool_tokens=POOL)
            s["design_index"] = i
            specs.append(s)
        configs.append({"config_id": s["config_id"], "split": "public", "seeds": seeds, "index": i,
                        "params": {"n_params_design": Nt, "n_flop_params": n_flop(d, L), "d_model": d,
                                   "n_layers": L, "aspect": d / L, "optimizer": opt, "lr": lr, "lr_ref": lr_ref,
                                   "weight_decay": wd, "batch_tokens": bt, "warmup_steps": warm, "schedule": sched,
                                   "cooldown_frac": round(cool, 4) if sched == "wsd" else 0.0,
                                   "final_lr_ratio": fr, "tokens": D, "chinchilla_ratio": D / (20 * Nt),
                                   "eval_every_tokens": ev, "sobol_u": [round(float(x), 6) for x in u]}})
    return configs, specs


if __name__ == "__main__":
    commit, n, qpath, pub_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    configs, specs = build(n)
    for s in specs:
        s.pop("design_index")
    write_queue(specs, qpath, commit)
    os.makedirs(pub_dir, exist_ok=True)
    pipe = {"code_repo": "github.com/dangxingyu/losscast-bench", "code_path": "fleet/gpu", "code_commit": commit,
            "data": f"mlfoundations/dclm-baseline-1.0-parquet global-shard_01, files in sorted order, first {POOL} tokens",
            "tokenizer": "EleutherAI/gpt-neox-20b", "seq_len": SEQ,
            "eval_sets": {"primary": "dclm_heldout (2^21 tokens, global-shard_10)",
                          "others": ["c4_en (first 2^21 tokens of allenai/c4 en validation shard 0)"]},
            "eval_every_tokens": "2^k per run with D/2^k in [20, 40)"}
    json.dump({"family": FAMILY, "pipeline": pipe, "recipe": __doc__,
               "sobol": {"generator": "scipy.stats.qmc.Sobol", "d": 11, "scramble": True, "seed": SOBOL_SEED, "n": n},
               "seeds": "0 and 1 for index % 4 == 0, else 0", "configs": configs},
              open(os.path.join(pub_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    print(len(configs), "configs", len(specs), "runs")
