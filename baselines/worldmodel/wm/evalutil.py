"""Prediction over every logged step and v1 scoring (EVAL_SPEC s3, via the repo's scorer copied to engine/lcb)."""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lcb.v1 import Target, score  # noqa: E402
from wm.model import collate, collate_causal  # noqa: E402


@torch.no_grad()
def predict(model, rend, runs, chinp, bs_tokens=24000, qchunk=64, amp=False, residual_fn=None, causal=False):
    """Returns {run_id: {step: loss}} for every step in each run's losses.json (the scored grid T_c)."""
    model.eval()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 inference, as the harness ran NCPL
    jobs = []
    for r in runs:
        p = rend.prefix(r)
        ms = rend.max_step(r)
        steps = sorted(r["losses"])
        for i in range(0, len(steps), qchunk):
            ch = steps[i:i + qchunk]
            jobs.append((r["run_id"], ch, p, [rend.qblock(s / ms) for s in ch]))
    jobs.sort(key=lambda j: len(j[2][0]))
    base = {r["run_id"]: residual_fn(r) for r in runs}
    out = {r["run_id"]: {} for r in runs}
    i = 0
    while i < len(jobs):
        L = len(jobs[i][2][0]) + sum(len(q[0]) for q in jobs[i][3])
        n = max(1, bs_tokens // max(L, 1))
        if causal and L > 1024:
            n = 1  # one long sequence per call: no padding mask, so SDPA can use its fused causal kernel
        chunk = jobs[i:i + n]
        i += n
        batch = (collate_causal if causal else collate)([(j[2], j[3], None) for j in chunk])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = model.forward_packed(batch).float().cpu().numpy()
        k = 0
        for rid, ch, _, _ in chunk:
            for s in ch:
                out[rid][s] = float(y[k]) + base[rid](s)
                k += 1
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return out


def targets_of(runs):
    return {r["run_id"]: Target(config_id=r["run_id"], family=r["family"],
                                total_steps=int(r["config"]["schedule"].get("total_steps") or max(r["losses"])),
                                seeds=[r["losses"]]) for r in runs}


def score_runs(preds, runs, n_boot=0):
    """v1 metrics per family (fail-closed); non-finite or <= 0 predictions are clipped to 1e-3 and counted."""
    bad = 0
    P = {}
    for rid, d in preds.items():
        P[rid] = {}
        for s, v in d.items():
            if not np.isfinite(v) or v <= 0:
                bad += 1
                v = 1e-3 if not np.isfinite(v) or v <= 0 else v
            P[rid][s] = v
    res = score(P, targets_of(runs), n_boot=n_boot)
    res.pop("per_config_unstable", None)
    res["n_clipped"] = bad
    return res


def summary(res):
    fam = {f: {k: r["metrics"][k] for k in ("cmae", "fmae", "frho", "huber")} | {"n": r["n_configs"]}
           for f, r in res["families"].items()}
    for f, r in res["families"].items():
        if r.get("ci95"):
            fam[f]["cmae_ci"] = r["ci95"].get("cmae")
    return {"families": fam, "macro_cmae": res["macro"]["metrics"].get("cmae"), "n_clipped": res.get("n_clipped", 0)}


def save_preds(preds, path):
    with gzip.open(path, "wt") as f:
        json.dump({"runs": [{"run_id": k, "predictions": {str(s): round(v, 5) for s, v in sorted(d.items())}}
                            for k, d in preds.items()]}, f)
