"""Run-spec construction for the LossCast GPU fleet (DATA_FLEET v1): shapes, specs, ids.

All GPU-fleet runs share one pipeline: GPT-NeoX-20B tokenizer (vocab padded to 50304),
training stream = DCLM-baseline-1.0 (global-shard_01, parquet mirror), primary eval =
`dclm_heldout` (2^21 tokens of global-shard_10), secondary eval = `c4_en` (first 2^21
tokens of allenai/c4 en validation shard 0). Evals at step 0, every `eval_every_tokens`
(a per-family constant), and the final step.
"""
import hashlib
import json

VOCAB = 50304
EVAL_TOKENS = 2 ** 21
STEPLAW_ARCH = {"activation": "gelu", "norm_type": "layernorm", "rope": False, "tied_embeddings": True}

# name: (n_layers, d_model, n_heads, d_ff)
SHAPES = {
    # small Llama-style ladder (head_dim 64, d_ff ~ 8/3 d rounded to 64)
    "s20": (6, 256, 4, 704),
    "s35": (8, 384, 6, 1024),
    "s60": (10, 512, 8, 1408),
    "s100": (12, 640, 10, 1728),
    "s160": (14, 768, 12, 2048),
    # Marin optimizer-study shapes as recorded in the NCPL/Marin data (32 layers, d_ff = 8/3 d)
    "m130": (32, 512, 8, 1365),
    "m300": (32, 768, 12, 2048),
    "m520": (32, 1024, 16, 2730),
    # StepLaw shapes as recorded in the NCPL/StepLaw data; used with STEPLAW_ARCH
    "sl72m": (6, 576, 9, 5016),
    "sl124m": (7, 768, 12, 6416),
    "sl200m": (7, 960, 15, 9368),
    "sl242m": (8, 1024, 16, 9552),
    "sl372m": (10, 1280, 20, 9472),
    "sl451m": (13, 1280, 20, 9048),
    "sl908m": (16, 2048, 32, 8192),
}


def fmt(x):
    return f"{x:.3g}".replace("e-0", "e-").replace("+", "")


def config_id(spec):
    c = {k: v for k, v in spec.items() if k not in ("run_id", "seed", "split_hint", "micro_batch", "pack",
                                                    "code_commit", "config_id")}
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def make_spec(family, shape, opt="adamw", lr=3e-3, wd=0.1, beta1=0.9, beta2=0.95, eps=1e-8,
              grad_clip=1.0, batch_tokens=2 ** 18, seq_len=2048, tokens=2 ** 29, sched="cosine",
              warmup_steps=None, warmup_frac=0.1, final_lr_ratio=0.0, cooldown_frac=0.2, seed=0,
              extra_opt=None, arch=None, short="", split="public", micro_tokens=2 ** 16,
              eval_every_tokens=2 ** 24, size_label=None, dims=None, train_pool_tokens=None):
    L, d, h, ff = dims if dims is not None else SHAPES[shape]
    model = {"arch": "transformer", "n_layers": L, "d_model": d, "n_heads": h, "n_kv_heads": h,
             "head_dim": d // h, "d_ff": ff, "vocab_size": VOCAB, "activation": "swiglu",
             "norm_type": "rmsnorm", "rope": True, "rope_theta": 10000.0, "tied_embeddings": False,
             "qk_norm": False, "init_std": 0.02}
    model.update(arch or {})
    assert eval_every_tokens % batch_tokens == 0, (eval_every_tokens, batch_tokens)
    assert batch_tokens % seq_len == 0
    total = tokens // batch_tokens
    ev = eval_every_tokens // batch_tokens
    warm = int(warmup_steps) if warmup_steps is not None else int(round(warmup_frac * total))
    sch = {"lr_schedule": sched, "warmup_steps": warm, "total_steps": total,
           "cooldown_steps": int(round(cooldown_frac * total)) if sched.startswith("wsd") else 0,
           "final_lr_ratio": final_lr_ratio}
    optd = {"name": opt, "lr": lr, "weight_decay": wd, "beta1": beta1, "beta2": beta2, "eps": eps,
            "grad_clip": grad_clip, "mup": False, "extra": dict(extra_opt or {})}
    bsz = batch_tokens // seq_len
    if train_pool_tokens:
        spec_pool = {"train_pool_tokens": int(train_pool_tokens)}
    else:
        spec_pool = {}
    spec = {
        "run_id": None, "family": family, "seed": seed,
        "model": model, "optimizer": optd,
        "data": {"dataset": "dclm_baseline_1.0", "tokenizer": "EleutherAI/gpt-neox-20b", "seq_len": seq_len,
                 "batch_tokens": batch_tokens, "tokens_total": total * batch_tokens, "mix": None,
                 "eval_dataset": "dclm_heldout", "eval_tokens": EVAL_TOKENS,
                 "other_eval_datasets": ["c4_en"],
                 "data_order": "DCLM token stream cut into seq_len+1 windows, permuted with numpy seed=seed; "
                               "step s uses windows [s*B,(s+1)*B)"},
        "schedule": sch, "eval_interval": ev, "eval_every_tokens": eval_every_tokens,
        "code_repo": "github.com/dangxingyu/losscast-bench (fleet/gpu)",
    }
    spec["data"].update(spec_pool)
    if spec_pool:  # the pool changes the data order: say so in the recorded data_order
        spec["data"]["data_order"] = spec["data"]["data_order"].replace(
            "DCLM token stream", f"first {int(train_pool_tokens)} tokens of the DCLM token stream")
    cid = config_id(spec)
    size = size_label or shape
    short = short or f"{opt}_lr{fmt(lr)}_bs{bsz}"
    spec["config_id"] = cid
    spec["run_id"] = f"lcv1_{family}_{size}_{short}_{cid[:6]}_s{seed}"
    spec["split_hint"] = split
    spec["micro_batch"] = max(1, min(bsz, micro_tokens // seq_len))
    return spec


def write_queue(specs, path, code_commit):
    ids = [s["run_id"] for s in specs]
    assert len(ids) == len(set(ids)), "duplicate run ids"
    with open(path, "w") as f:
        for s in specs:
            f.write(json.dumps(dict(s, code_commit=code_commit)) + "\n")
    return len(specs)
