"""A-MARIN-NCC public fleet design (tpufleet, 2026-11-26): broad Sobol design over size, width/depth, optimizer
family, lr, wd, batch, warmup, schedule, token budget, beta2/momentum, Muon adam_lr / WSD decay fraction, min-lr.

    python make_public.py OUT_DIR SPEC_DIR

Pipeline fixed (= A-MARIN-NCC): Levanter Llama (SwiGLU, FF 4d, untied, RMSNorm, RoPE, head_dim 64), Llama-3
tokenizer, Marin Nemotron-CC mix, seq 4096, Paloma c4_en (primary) + dolma-v1_5 + wikitext_103 eval in full,
exactly N_EVAL evals at fixed token intervals, the last at the final step.
Size is non-embedding params N = L * 16 d^2 (approximately), 20M..260M with mass below 150M; the Marin 32-layer
d768 "300m" shape is reserved for the hidden A-MARIN-NCC test (never in this design).
Seeds: configs with int(config_id, 16) % 4 == 0 get seeds 0 and 1, the rest seed 0 (amended 2026-11-26 19:40 from
index % 4 == 0, which selects one size stratum of the Sobol sequence).
"""
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sobol import sobol  # noqa: E402

SCRAMBLE_SEED = 20261126 + 7
N = 512
N_EVAL = 30
SEQ = 4096
VOCAB = 128256
FAMILY = "A-MARIN-NCC"
EVAL_SETS = ["c4_en", "dolma-v1_5", "wikitext_103"]
OPTS = ["adamw", "nadamw", "muon", "lion", "cautious"]
DIMS = ["size", "aspect", "optimizer", "lr", "wd", "batch", "warmup", "schedule", "tokens", "beta2_or_momentum",
        "adam_lr_or_decay", "min_lr"]
BOX = {
    "size_nonembed": [20e6, 260e6, "log, u^1.4 (mass below 150M)"],
    "aspect_d_over_L": [16, 96, "log"],
    "d_model": [256, 1024, "multiple of 128"], "n_layers": [4, 32, "int"],
    "chinchilla_mult": [0.25, 2.0, "log; tokens = mult * 20 * N"],
    "batch_seqs": [32, 256, "log2 grid {32,48,64,96,128,192,256}; then >= tokens/40000 steps and steps >= 400"],
    "schedule": ["cosine", "linear", "wsd (linear decay over last 10-30%)"],
    "min_lr_ratio": [0.0, 0.1, "two levels"],
    "adamw": {"lr": [1e-3, 1.6e-2, "log"], "wd": [0.0, 0.3], "beta2": [0.9, 0.99], "warmup_frac": [0.01, 0.2]},
    "nadamw": {"lr": [1e-3, 1.6e-2, "log"], "wd": [0.0, 0.3], "beta2": [0.9, 0.99], "warmup_frac": [0.01, 0.2]},
    "cautious": {"lr": [1e-3, 1.6e-2, "log"], "wd": [0.0, 0.3], "beta2": [0.9, 0.99], "warmup_frac": [0.01, 0.2]},
    "lion": {"lr": [1e-4, 2e-3, "log"], "wd": [0.0, 1.0], "beta2": [0.95, 0.99], "warmup_frac": [0.01, 0.2]},
    "muon": {"lr": [4e-3, 4e-2, "log"], "adam_lr": [5e-4, 8e-3, "log"], "wd": [0.0, 0.2], "momentum": [0.9, 0.98],
             "warmup_frac": [0.0, 0.05]},
}
BATCHES = [32, 48, 64, 96, 128, 192, 256]


def sig(x, n=3):
    return float(f"{x:.{n}g}")


def lin(u, lo, hi):
    return lo + u * (hi - lo)


def logu(u, lo, hi):
    return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def nonembed(d, L):
    return L * (4 * d * d + 3 * d * 4 * d + 2 * d) + d


def flops_per_token(d, L):
    return (6 * (nonembed(d, L) + d * VOCAB) + 12 * L * d * SEQ) * 4 / 3  # x4/3: gradient checkpointing


def shape(u_size, u_aspect):
    n_target = logu(u_size ** 1.4, 20e6, 260e6)
    r = logu(u_aspect, 16, 96)
    d = (n_target * r / 16) ** (1 / 3)
    d = int(min(1024, max(256, round(d / 128) * 128)))
    L = int(min(32, max(4, round(n_target / (16 * d * d)))))
    if d == 768 and L == 32:
        L = 30  # the 32-layer d768 Marin shape is hidden-only
    return d, L


def build(i, u):
    d, L = shape(u[0], u[1])
    ne = nonembed(d, L)
    opt = OPTS[min(int(u[2] * len(OPTS)), len(OPTS) - 1)]
    b = BOX[opt]
    mult = logu(u[8], 0.25, 2.0)
    tokens = mult * 20 * ne
    batch = BATCHES[min(int(u[5] * len(BATCHES)), len(BATCHES) - 1)]
    while batch > 32 and tokens / (batch * SEQ) < 400:
        batch = BATCHES[BATCHES.index(batch) - 1]
    while batch < 256 and tokens / (batch * SEQ) > 40000:
        batch = BATCHES[BATCHES.index(batch) + 1]
    steps_raw = tokens / (batch * SEQ)
    spe = max(1, round(steps_raw / N_EVAL))
    steps = spe * N_EVAL
    sched_u = u[7]
    if sched_u < 1 / 3:
        sched, decay = "cosine", None
    elif sched_u < 2 / 3:
        sched, decay = "linear", None
    else:
        sched, decay = "linear", sig(lin(u[10], 0.1, 0.3), 2)  # WSD: stable, then linear decay over last `decay`
    min_lr = 0.0 if u[11] < 0.5 else 0.1
    o = {"learning_rate": sig(logu(u[3], *b["lr"][:2])), "weight_decay": sig(lin(u[4], *b["wd"][:2]), 3),
         "warmup": sig(lin(u[6], *b["warmup_frac"][:2]), 2), "min_lr_ratio": min_lr, "lr_schedule": sched}
    if decay is not None:
        o["decay"] = decay
    if opt in ("adamw", "nadamw"):
        o.update(type="adam", beta1=0.9, beta2=sig(lin(u[9], *b["beta2"][:2])), epsilon=1e-10, max_grad_norm=1.0,
                 nesterov=(opt == "nadamw"))
    elif opt == "cautious":
        o.update(type="cautious", beta1=0.95, beta2=sig(lin(u[9], *b["beta2"][:2])), epsilon=1e-10, max_grad_norm=1.0)
    elif opt == "lion":
        o.update(type="lion", beta1=0.9, beta2=sig(lin(u[9], *b["beta2"][:2])), max_grad_norm=1.0)
    else:  # muon
        o.update(type="muon", adam_lr=sig(logu(u[10] if decay is None else 1 - u[10], *b["adam_lr"][:2])),
                 momentum=sig(lin(u[9], *b["momentum"][:2])), beta1=0.8, beta2=0.98, epsilon=1e-15,
                 muon_epsilon=1e-5, max_grad_norm=1.0)
    model = {"hidden_dim": d, "intermediate_dim": 4 * d, "num_layers": L, "num_heads": d // 64}
    train = {"batch_size": batch, "seq_len": SEQ, "num_train_steps": steps, "steps_per_eval": spe}
    canon = {"model": model, "optimizer": o, "train": train, "eval_sets": EVAL_SETS,
             "pipeline": "levanter-llama/nemotron-mix/llama3/paloma"}
    cid = hashlib.sha1(json.dumps(canon, sort_keys=True).encode()).hexdigest()[:12]
    flops = flops_per_token(d, L) * steps * batch * SEQ
    return {"config_id": cid, "sobol_index": i, "split": "public", "optimizer_family": opt,
            # Amended 2026-11-26 19:40: seed rule by config hash (index % 4 is collinear with the size dimension in a
            # Sobol sequence); the design file records the 8 index-rule seed-1 runs submitted before the amendment.
            "seeds": [0, 1] if int(cid, 16) % 4 == 0 else [0],
            "params": {"model": model, "optimizer": o, "train": train, "chinchilla_mult": sig(mult),
                       "n_params_nonembed": ne, "n_params": ne + 2 * VOCAB * d},
            "est_train_flops": flops}


def main():
    out_dir, spec_dir = Path(sys.argv[1]), Path(sys.argv[2])
    pts = sobol(N + 1, len(DIMS), SCRAMBLE_SEED)[1:]  # drop the first point (shifted origin)
    configs = [build(i, u) for i, u in enumerate(pts)]
    assert len({c["config_id"] for c in configs}) == len(configs)
    design = {"family": FAMILY, "agent": "tpufleet", "created": "2026-11-26",
              "pipeline": {"code_repo": "github.com/marin-community/marin", "code_commit": "7f11f92f2da1dccdce2e05d3dfdb9dc9c3627b78",
                           "fleet_code": "fleet/tpu/lc_train.py", "data": "Marin Nemotron-CC mix (7 NCC buckets + StarCoderData 0.25 + Proof-Pile-2 0.055)",
                           "tokenizer": "meta-llama/Meta-Llama-3.1-8B", "seq_len": SEQ,
                           "eval_sets": {"primary": "paloma/c4_en", "others": ["paloma/dolma-v1_5", "paloma/wikitext_103"]},
                           "eval_every": f"total_steps / {N_EVAL} steps (fixed token interval per run)"},
              "box": BOX, "sobol": {"scramble_seed": SCRAMBLE_SEED, "n": N, "dims": DIMS, "skip_first": True,
                                    "generator": "design/sobol.py (Joe-Kuo, random digital shift)"},
              "seeds": {"rule": "int(config_id, 16) % 4 == 0: seeds [0, 1]; else [0] (amended 2026-11-26 19:40)"},
              "run_order": "by estimated cost (short runs first); any unfinished configs are simply absent",
              "configs": configs}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "design_A-MARIN-NCC-fleet.json").write_text(json.dumps(design, indent=1))
    spec_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for c in configs:
        for s in c["seeds"]:
            p = c["params"]
            rid = f"p{c['sobol_index']:03d}-{c['config_id'][:6]}-s{s}"
            spec = {"run_id": rid, "family": FAMILY, "split_dir": "public", "seed": s, "config_id": c["config_id"],
                    "model": p["model"], "optimizer": p["optimizer"],
                    "train": {**p["train"], "train_log_every": 10, "ckpt_minutes": 15},
                    "eval_sets": EVAL_SETS, "data_mix": "nemotron", "est_train_flops": c["est_train_flops"],
                    "sobol_index": c["sobol_index"], "chinchilla_mult": p["chinchilla_mult"]}
            (spec_dir / f"{rid}.json").write_text(json.dumps(spec, indent=1))
            n += 1
    print(f"{len(configs)} configs, {n} run specs")


if __name__ == "__main__":
    main()
