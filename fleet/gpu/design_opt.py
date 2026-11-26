"""Design of the B-OPT-gpu family (OOD axis = optimizer).

Pipeline and recipe as gpu-steplaw (StepLaw shape sl72m, seq 1024, 4 tokens/param = 285M tokens, wd 0.1,
grad clip 1.0, warmup min(2000, 20%), cosine to lr 1e-5, eval every 2^23 tokens), batch fixed at the
StepLaw B* rounded to a power of two (2^15 tokens), and the optimizer varied:
  public (in-support: optimizers present in the benchmark's train/val data):
      nadamw, cautious, mars, muon  at lr in {0.5, 1, 2} x lr*;  lion at {0.1, 0.2, 0.4} x lr*
      (lr* = StepLaw AdamW optimum for sl72m); 2 seeds on the middle lr of each optimizer.
  hidden (absent from train/val): ademamix (alpha 5, beta3 0.999, warm-up over the whole run), signum,
      adafactor, sfadamw (schedule-free, constant lr after warm-up; evaluated at the averaged iterate);
      2 lrs each drawn log-uniformly in the optimizer's box ([lr*/2, 2 lr*], signum [lr*/10, lr*/2.5])
      with the secret seed; 2 seeds each.
AdamW at this batch is in gpu-steplaw public (Sobol points near it) and is re-run here as the reference
(public, lrs {0.5,1,2} x lr*, 2 seeds on lr*).
"""
import json
import math
import os
import sys

import numpy as np

from design_steplaw import EVAL_EVERY, MULT, SEQ, n_params
from fleet import STEPLAW_ARCH, make_spec, write_queue

FAMILY = "B-OPT-gpu"
SHAPE = "sl72m"
BT = 2 ** 15


def spec(opt, lr, sd, split, extra=None, sched="cosine"):
    N = n_params(SHAPE)
    D = int(round(MULT * N / EVAL_EVERY)) * EVAL_EVERY
    total = D // BT
    return make_spec(FAMILY, SHAPE, opt=opt, lr=lr, wd=0.1, batch_tokens=BT, seq_len=SEQ, tokens=D, sched=sched,
                     warmup_steps=min(2000, int(round(0.2 * total))),
                     final_lr_ratio=(1e-5 / lr) if sched == "cosine" else 1.0, seed=sd, arch=STEPLAW_ARCH,
                     split=split, eval_every_tokens=EVAL_EVERY, size_label="72m", short=f"{opt}_lr{lr:.3g}",
                     extra_opt=extra)


if __name__ == "__main__":
    commit, priv_dir, pub_dir, qdir = sys.argv[1:5]
    N = n_params(SHAPE)
    D = int(round(MULT * N / EVAL_EVERY)) * EVAL_EVERY
    lr_star = 1.79 * N ** -0.713 * D ** 0.307
    total = D // BT
    pub, hid = [], []
    for opt in ["adamw", "nadamw", "cautious", "mars", "muon", "lion"]:
        mults = [0.1, 0.2, 0.4] if opt == "lion" else [0.5, 1.0, 2.0]
        for i, m in enumerate(mults):
            lr = float(f"{lr_star * m:.3g}")
            for sd in ([0, 1] if i == 1 else [0]):
                pub.append(spec(opt, lr, sd, "public"))
    secret = json.load(open(os.path.join(priv_dir, "design_secret.json")))["hidden_sobol_seed"]
    rng = np.random.default_rng(secret + 202)
    for opt in ["ademamix", "signum", "adafactor", "sfadamw"]:
        lo, hi = (lr_star / 10, lr_star / 2.5) if opt == "signum" else (lr_star / 2, lr_star * 2)
        extra = {"alpha": 5.0, "beta3": 0.999, "t_warmup": total} if opt == "ademamix" else None
        sched = "constant" if opt == "sfadamw" else "cosine"
        u = (rng.random() + np.array([0.0, 0.5])) % 1.0  # 2 stratified points
        for x in sorted(u):
            lr = float(f"{math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))):.3g}")
            for sd in (0, 1):
                hid.append(spec(opt, lr, sd, "hidden", extra, sched))
    os.makedirs(qdir, exist_ok=True)
    os.makedirs(pub_dir, exist_ok=True)
    write_queue(pub, os.path.join(qdir, "bopt_public.jsonl"), commit)
    write_queue(hid, os.path.join(priv_dir, "queue_bopt_hidden.jsonl"), commit)
    cfg = lambda ss: sorted({(s["config_id"], s["optimizer"]["name"], s["optimizer"]["lr"]) for s in ss})
    json.dump({"family": FAMILY, "recipe": __doc__, "code_commit": commit, "lr_star": lr_star,
               "configs": [dict(config_id=c, opt=o, lr=l, split="public") for c, o, l in cfg(pub)],
               "hidden_summary": {"optimizers": ["ademamix", "signum", "adafactor", "sfadamw"], "lrs_per_opt": 2,
                                  "seeds": 2, "n_configs": len(cfg(hid))}},
              open(os.path.join(pub_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    json.dump({"family": FAMILY, "recipe": __doc__, "code_commit": commit, "lr_star": lr_star,
               "configs": [dict(config_id=c, opt=o, lr=l, split="hidden") for c, o, l in cfg(hid)]},
              open(os.path.join(priv_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    print(len(pub), "public runs,", len(hid), "hidden runs; lr* =", lr_star)
