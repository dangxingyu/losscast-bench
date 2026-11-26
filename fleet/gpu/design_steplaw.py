"""Design of the gpu-steplaw family (DATA_FLEET section 4). Writes design.json (public part),
the private design (hidden part) and the run queues.

Recipe (StepLaw, as recorded in the benchmark's StepLaw data): StepLaw shapes (non-gated GELU FFN,
LayerNorm, learned positions, tied embeddings), seq_len 1024, AdamW(0.9, 0.95), eps 1e-8, wd 0.1,
grad clip 1.0, warmup min(2000, 20% of steps), cosine to min-lr 1e-5 (final_lr_ratio = 1e-5/lr).
Tokens: 4 tokens per parameter (fixed multiplier for the whole family; StepLaw's ~20 does not fit
tonight's budget; 4 is inside StepLaw's own range at 242M-451M).
Box (relative to the StepLaw fit lr* = 1.79 N^-0.713 D^0.307, B* = 0.58 D^0.571 tokens):
  lr in [lr*/4, 4 lr*] (log-uniform), log2(batch_tokens) in [log2 B* - 2, log2 B* + 2] rounded,
  clamped to [2^13, 2^19] tokens. Points: 2-D Sobol (Gray-code, digital-shift scrambled, seed 0),
  a separate stream per size (public: shift seed = size index; hidden: a secret seed stored
  only in private/gpudata/design_secret.json, so hidden configs cannot be regenerated from this code).
Splits: public sl72m (12 cfg, 2 seeds all), sl124m (10, 2 seeds on 3), sl200m (6, 2 seeds on 2),
sl372m (1, 2 seeds; largest public -> val); hidden sl451m (2-3 cfg, 2 seeds always).
"""
import json
import math
import os
import sys

import numpy as np

from fleet import SHAPES, STEPLAW_ARCH, VOCAB, make_spec, write_queue

FAMILY = "gpu-steplaw"
MULT = 4
EVAL_EVERY = 2 ** 23
SEQ = 1024


def sobol2(n, seed):
    """First n points of the 2-D Sobol sequence (dims: van der Corput; poly x+1), digital shift."""
    v0 = [1 << (31 - k) for k in range(32)]
    v1 = [1 << 31]
    for _ in range(31):
        v1.append(v1[-1] ^ (v1[-1] >> 1))
    rng = np.random.default_rng(seed)
    shift = rng.integers(0, 2 ** 32, size=2, dtype=np.uint64)
    x = [0, 0]
    out = []
    for i in range(n):
        out.append([((x[d] ^ int(shift[d])) & 0xFFFFFFFF) / 2 ** 32 for d in range(2)])
        c = (~i & (i + 1)).bit_length() - 1  # index of lowest zero bit of i
        x[0] ^= v0[c]
        x[1] ^= v1[c]
    return out


def n_params(shape):
    L, d, h, ff = SHAPES[shape]
    per = 4 * d * d + 2 * d * ff + 4 * d  # attn + non-gated FFN + 2 LayerNorms (w,b)
    return L * per + VOCAB * d + SEQ * d + 2 * d  # tied embedding + learned positions + final LN


PLAN = [  # shape, n_configs, n_with_2_seeds, split
    ("sl72m", 12, 12, "public"),
    ("sl124m", 10, 3, "public"),
    ("sl200m", 6, 2, "public"),
    ("sl372m", 1, 1, "public"),
    ("sl451m", 3, 3, "hidden"),
]


def build(hidden_seed):
    configs, specs = [], []
    for si, (shape, n, n2, split) in enumerate(PLAN):
        N = n_params(shape)
        D = int(round(MULT * N / EVAL_EVERY)) * EVAL_EVERY
        lr_star = 1.79 * N ** -0.713 * D ** 0.307
        b_star = 0.58 * D ** 0.571
        pts = sobol2(n, seed=si if split == "public" else hidden_seed)
        for j, (u, w) in enumerate(pts):
            lr = float(f"{lr_star * 4 ** (2 * u - 1):.3g}")
            lb = int(round(math.log2(b_star) - 2 + 4 * w))
            bt = 2 ** min(19, max(13, lb))
            total = D // bt
            seeds = [0, 1] if j < n2 else [0]
            for sd in seeds:
                s = make_spec(FAMILY, shape, opt="adamw", lr=lr, wd=0.1, beta1=0.9, beta2=0.95, eps=1e-8,
                              grad_clip=1.0, batch_tokens=bt, seq_len=SEQ, tokens=D, sched="cosine",
                              warmup_steps=min(2000, int(round(0.2 * total))), final_lr_ratio=1e-5 / lr,
                              seed=sd, arch=STEPLAW_ARCH, split=split, eval_every_tokens=EVAL_EVERY,
                              size_label=shape[2:], short=f"lr{lr:.3g}_bs{bt // SEQ}")
                specs.append(s)
            configs.append({"config_id": s["config_id"], "split": split, "seeds": seeds,
                            "params": {"shape": shape, "n_params_design": N, "tokens": D, "lr": lr,
                                       "batch_tokens": bt, "sobol_u": [u, w], "lr_star": lr_star,
                                       "b_star_tokens": b_star}})
    return configs, specs


def est_minutes(s):
    N = n_params("sl" + s["run_id"].split("_")[2])
    return 6 * N * s["data"]["tokens_total"] / 0.9e15 / 60 * 1.2 + 1.0


if __name__ == "__main__":
    commit = sys.argv[1]
    outdir = sys.argv[2]  # engine/queues
    pub_dir, priv_dir = sys.argv[3], sys.argv[4]
    # hidden configs use a secret scramble seed kept only in the private directory
    hidden_seed = json.load(open(os.path.join(priv_dir, "design_secret.json")))["hidden_sobol_seed"]
    configs, specs = build(hidden_seed)
    box = {"lr": ["lr*/4", "4 lr*", "log"], "batch_tokens": ["B*/4", "4 B*", "log2, rounded, clamp [2^13, 2^19]"],
           "lr_star": "1.79 N^-0.713 D^0.307 (StepLaw)", "B_star": "0.58 D^0.571 tokens (StepLaw)",
           "tokens": f"{MULT} x n_params rounded to eval grid"}
    pipe = {"code_repo": "github.com/dangxingyu/losscast-bench", "code_path": "fleet/gpu", "code_commit": commit,
            "data": "mlfoundations/dclm-baseline-1.0-parquet global-shard_01 (first 3.09B tokens)",
            "tokenizer": "EleutherAI/gpt-neox-20b", "seq_len": SEQ,
            "eval_sets": {"primary": "dclm_heldout (2^21 tokens, global-shard_10)",
                          "others": ["c4_en (first 2^21 tokens of allenai/c4 en validation shard 0)"]},
            "eval_every_tokens": EVAL_EVERY}
    base = {"family": FAMILY, "pipeline": pipe, "box": box, "sobol": {"scramble": "digital shift", "seed": "size index", "dims": ["lr", "batch"]},
            "seeds": [0, 1], "recipe": __doc__}
    os.makedirs(pub_dir, exist_ok=True)
    os.makedirs(priv_dir, exist_ok=True)
    json.dump(dict(base, configs=[c for c in configs if c["split"] == "public"],
                   hidden_summary={"sizes": ["451m"], "n_configs": sum(c["split"] == "hidden" for c in configs),
                                   "seeds": 2}),
              open(os.path.join(pub_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    json.dump(dict(base, configs=configs), open(os.path.join(priv_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    os.makedirs(outdir, exist_ok=True)
    pub = [s for s in specs if s["split_hint"] == "public"]
    hid = [s for s in specs if s["split_hint"] == "hidden"]
    write_queue(pub, os.path.join(outdir, "steplaw_public.jsonl"), commit)
    write_queue(hid, os.path.join(priv_dir, "queue_steplaw_hidden.jsonl"), commit)  # never in the workspace
    for name, ss in (("public", pub), ("hidden", hid)):
        print(name, len(ss), "runs", f"{sum(est_minutes(s) for s in ss):.0f} est GPU-min")
    for c in configs:
        if c["split"] == "public":
            p = c["params"]
            print(p["shape"], p["tokens"] / 1e6, "Mtok lr", p["lr"], "bs", p["batch_tokens"], c["seeds"])
