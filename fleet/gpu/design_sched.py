"""Design of the B-SCHED-gpu family (hidden test; OOD axis = LR schedule).

Pipeline and recipe identical to gpu-steplaw (StepLaw shapes, AdamW(0.9,0.95), wd 0.1, warmup
min(2000, 20%), 4 tokens/param, seq 1024, eval every 2^23 tokens, final lr 1e-5) except the schedule:
  wsd (linear cooldown over the last 10%, 20%, 30% of steps) and wsd_sqrt (1-sqrt cooldown, 20%).
In-support public calibration = the cosine runs of gpu-steplaw at the same sizes (same pipeline).
Configs: sizes sl72m and sl124m; per size 2 (lr, batch) points drawn in the gpu-steplaw box with a secret
seed (private/gpudata/design_secret.json); every (point, schedule) pair is run with seeds 0 and 1.
"""
import json
import math
import os
import sys

from design_steplaw import EVAL_EVERY, MULT, SEQ, n_params, sobol2
from fleet import STEPLAW_ARCH, make_spec, write_queue

FAMILY = "B-SCHED-gpu"
SCHEDS = [("wsd", 0.1), ("wsd", 0.2), ("wsd", 0.3), ("wsd_sqrt", 0.2)]

if __name__ == "__main__":
    commit, priv_dir, pub_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    secret = json.load(open(os.path.join(priv_dir, "design_secret.json")))["hidden_sobol_seed"]
    specs, configs = [], []
    for si, shape in enumerate(["sl72m", "sl124m"]):
        N = n_params(shape)
        D = int(round(MULT * N / EVAL_EVERY)) * EVAL_EVERY
        lr_star = 1.79 * N ** -0.713 * D ** 0.307
        b_star = 0.58 * D ** 0.571
        for u, w in sobol2(2, seed=secret + 101 + si):
            lr = float(f"{lr_star * 4 ** (2 * u - 1):.3g}")
            bt = 2 ** min(19, max(13, int(round(math.log2(b_star) - 2 + 4 * w))))
            total = D // bt
            for sched, cf in SCHEDS:
                for sd in (0, 1):
                    s = make_spec(FAMILY, shape, opt="adamw", lr=lr, wd=0.1, batch_tokens=bt, seq_len=SEQ,
                                  tokens=D, sched=sched, cooldown_frac=cf,
                                  warmup_steps=min(2000, int(round(0.2 * total))), final_lr_ratio=1e-5 / lr,
                                  seed=sd, arch=STEPLAW_ARCH, split="hidden", eval_every_tokens=EVAL_EVERY,
                                  size_label=shape[2:], short=f"{sched}{int(cf*100)}_lr{lr:.3g}_bs{bt // SEQ}")
                    specs.append(s)
                configs.append({"config_id": s["config_id"], "split": "hidden", "seeds": [0, 1],
                                "params": {"shape": shape, "lr": lr, "batch_tokens": bt, "sched": sched,
                                           "cooldown_frac": cf, "tokens": D}})
    json.dump({"family": FAMILY, "recipe": __doc__, "code_commit": commit, "configs": configs},
              open(os.path.join(priv_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    os.makedirs(pub_dir, exist_ok=True)
    json.dump({"family": FAMILY, "recipe": __doc__, "code_commit": commit,
               "hidden_summary": {"sizes": ["72m", "124m"], "schedules": ["wsd 10/20/30% linear", "wsd 20% 1-sqrt"],
                                  "n_configs": len(configs), "seeds": 2},
               "public_calibration": "gpu-steplaw public runs at 72m and 124m (cosine)"},
              open(os.path.join(pub_dir, f"design_{FAMILY}.json"), "w"), indent=1)
    write_queue(specs, os.path.join(priv_dir, "queue_bsched_hidden.jsonl"), commit)
    print(len(specs), "hidden runs")
