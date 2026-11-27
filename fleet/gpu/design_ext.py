"""Extensions of the first-generation GPU families (same pipeline, code and recipe; more configs).

gpu-steplaw  hidden: 451m = the first 10 points of the hidden Sobol stream (the first 3 are the original hidden
             configs), 372m = 6 points of a second secret stream; 2 seeds each. public: the original design.
B-SCHED-gpu  hidden: per size (72m, 124m) the first 6 points of the original secret stream (the first 2 are the
             original configs) x 4 schedules x 2 seeds.
B-OPT-gpu    hidden: the original 2 lrs per optimizer + 2 more per optimizer from a second secret stream
             (interleaved strata), 2 seeds each. public: the original 24 runs.
All secret seeds derive from private/.../design_secret.json; hidden configs cannot be regenerated without it.
Writes: PUBLIC queue (first-generation public runs) and PRIVATE queue + design files (hidden runs).
Usage: python design_ext.py CODE_COMMIT SECRET_JSON PRIV_DIR PUB_QUEUE
"""
import json
import math
import os
import sys

import numpy as np

import design_opt as dopt
import design_sched as dsch
import design_steplaw as dsl
from fleet import STEPLAW_ARCH, make_spec, write_queue


def steplaw_spec(shape, u, w, sd, split):
    N = dsl.n_params(shape)
    D = int(round(dsl.MULT * N / dsl.EVAL_EVERY)) * dsl.EVAL_EVERY
    lr_star = 1.79 * N ** -0.713 * D ** 0.307
    b_star = 0.58 * D ** 0.571
    lr = float(f"{lr_star * 4 ** (2 * u - 1):.3g}")
    bt = 2 ** min(19, max(13, int(round(math.log2(b_star) - 2 + 4 * w))))
    total = D // bt
    s = make_spec(dsl.FAMILY, shape, opt="adamw", lr=lr, wd=0.1, beta1=0.9, beta2=0.95, eps=1e-8,
                  grad_clip=1.0, batch_tokens=bt, seq_len=dsl.SEQ, tokens=D, sched="cosine",
                  warmup_steps=min(2000, int(round(0.2 * total))), final_lr_ratio=1e-5 / lr,
                  seed=sd, arch=STEPLAW_ARCH, split=split, eval_every_tokens=dsl.EVAL_EVERY,
                  size_label=shape[2:], short=f"lr{lr:.3g}_bs{bt // dsl.SEQ}")
    return s, dict(shape=shape, lr=lr, batch_tokens=bt, tokens=D, sobol_u=[u, w])


def sched_spec(shape, u, w, sched, cf, sd):
    N = dsl.n_params(shape)
    D = int(round(dsl.MULT * N / dsl.EVAL_EVERY)) * dsl.EVAL_EVERY
    lr_star = 1.79 * N ** -0.713 * D ** 0.307
    b_star = 0.58 * D ** 0.571
    lr = float(f"{lr_star * 4 ** (2 * u - 1):.3g}")
    bt = 2 ** min(19, max(13, int(round(math.log2(b_star) - 2 + 4 * w))))
    total = D // bt
    s = make_spec(dsch.FAMILY, shape, opt="adamw", lr=lr, wd=0.1, batch_tokens=bt, seq_len=dsl.SEQ,
                  tokens=D, sched=sched, cooldown_frac=cf,
                  warmup_steps=min(2000, int(round(0.2 * total))), final_lr_ratio=1e-5 / lr,
                  seed=sd, arch=STEPLAW_ARCH, split="hidden", eval_every_tokens=dsl.EVAL_EVERY,
                  size_label=shape[2:], short=f"{sched}{int(cf*100)}_lr{lr:.3g}_bs{bt // dsl.SEQ}")
    return s, dict(shape=shape, lr=lr, batch_tokens=bt, sched=sched, cooldown_frac=cf, tokens=D)


def main():
    commit, secret_path, priv_dir, pub_queue = sys.argv[1:5]
    secret = json.load(open(secret_path))["hidden_sobol_seed"]
    pub, hid, cfgs = [], [], []

    prio = {}

    def add(lst, s, fam, params, pr):
        prio[s["run_id"]] = pr
        lst.append(s)
        if s["seed"] == 0:
            cfgs.append(dict(family=fam, config_id=s["config_id"], split=s["split_hint"], params=params, seeds=[0, 1]))

    # gpu-steplaw public (original design: same points, same ids)
    for si, (shape, n, n2, split) in enumerate(dsl.PLAN):
        if split != "public":
            continue
        for j, (u, w) in enumerate(dsl.sobol2(n, seed=si)):
            for sd in ([0, 1] if j < n2 else [0]):
                s, p = steplaw_spec(shape, u, w, sd, "public")
                add(pub, s, dsl.FAMILY, p, 1)
    # gpu-steplaw hidden 451m (10 points of the original hidden stream) and 372m (second secret stream)
    for j, (u, w) in enumerate(dsl.sobol2(10, seed=secret)):
        for sd in (0, 1):
            s, p = steplaw_spec("sl451m", u, w, sd, "hidden")
            add(hid, s, dsl.FAMILY, p, 0 if j < 3 else 2 + j)
    for j, (u, w) in enumerate(dsl.sobol2(6, seed=secret + 300)):
        for sd in (0, 1):
            s, p = steplaw_spec("sl372m", u, w, sd, "hidden")
            add(hid, s, dsl.FAMILY, p, 2 + j)
    # B-SCHED-gpu hidden
    for si, shape in enumerate(["sl72m", "sl124m"]):
        for j, (u, w) in enumerate(dsl.sobol2(6, seed=secret + 101 + si)):
            for sched, cf in dsch.SCHEDS:
                for sd in (0, 1):
                    s, p = sched_spec(shape, u, w, sched, cf, sd)
                    add(hid, s, dsch.FAMILY, p, 1 if j < 2 else 1 + j)
    # B-OPT-gpu public (original) and hidden (original + extension)
    N = dsl.n_params(dopt.SHAPE)
    D = int(round(dsl.MULT * N / dsl.EVAL_EVERY)) * dsl.EVAL_EVERY
    lr_star = 1.79 * N ** -0.713 * D ** 0.307
    total = D // dopt.BT
    for opt in ["adamw", "nadamw", "cautious", "mars", "muon", "lion"]:
        mults = [0.1, 0.2, 0.4] if opt == "lion" else [0.5, 1.0, 2.0]
        for i, m in enumerate(mults):
            lr = float(f"{lr_star * m:.3g}")
            for sd in ([0, 1] if i == 1 else [0]):
                add(pub, dopt.spec(opt, lr, sd, "public"), dopt.FAMILY, dict(opt=opt, lr=lr), 1)
    rng2 = np.random.default_rng(secret + 203)
    rng = np.random.default_rng(secret + 202)
    for opt in ["ademamix", "signum", "adafactor", "sfadamw"]:
        lo, hi = (lr_star / 10, lr_star / 2.5) if opt == "signum" else (lr_star / 2, lr_star * 2)
        extra = {"alpha": 5.0, "beta3": 0.999, "t_warmup": total} if opt == "ademamix" else None
        sched = "constant" if opt == "sfadamw" else "cosine"
        u = (rng.random() + np.array([0.0, 0.5])) % 1.0
        u2 = (u[0] + rng2.random() * 0.5 + np.array([0.0, 0.5])) % 1.0  # inside the other halves of strata
        for x, pr in [(x, 1) for x in sorted(u)] + [(x, 3) for x in sorted(u2)]:
            lr = float(f"{math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))):.3g}")
            for sd in (0, 1):
                add(hid, dopt.spec(opt, lr, sd, "hidden", extra, sched), dopt.FAMILY, dict(opt=opt, lr=lr), pr)
    ids = [s["run_id"] for s in pub + hid]
    dup = len(ids) - len(set(ids))
    # B-OPT extension may coincide with an original lr after rounding: drop exact duplicates
    seen, hid2 = set(), []
    for s in hid:
        if s["run_id"] not in seen:
            seen.add(s["run_id"])
            hid2.append(s)
    os.makedirs(priv_dir, exist_ok=True)
    write_queue(pub, pub_queue, commit)
    write_queue(hid2, os.path.join(priv_dir, "queue_hidden_ext.jsonl"), commit)
    json.dump({r: prio[r] for r in seen}, open(os.path.join(priv_dir, "queue_hidden_ext_prio.json"), "w"))
    json.dump({"doc": __doc__, "code_commit": commit, "configs": cfgs},
              open(os.path.join(priv_dir, "design_ext_firstgen.json"), "w"), indent=1)
    print(len(pub), "public runs,", len(hid2), "hidden runs", f"({dup} duplicate ids dropped)")


if __name__ == "__main__":
    main()
