"""Blow-up anatomy (public runs only): eval loss and training grad norm vs step for the runs that blew up
and the stable seed of the same config. Output: notes/results/fig_blowups.png, blowups.json."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def _env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"set {name} (see fleet/gpu/README.md, 'Paths')")
    return v


PUB = _env("LOSSCAST_PUBLIC_DIR")
OUT = os.path.join(_env("LOSSCAST_WORKSPACE"), "notes/results")
RUNS = ["lcv1_gpu-steplaw_200m_lr0.00297_bs32_ab264e_s0", "lcv1_gpu-steplaw_200m_lr0.00297_bs32_ab264e_s1",
        "lcv1_gpu-steplaw_372m_lr0.00215_bs32_803924_s0", "lcv1_gpu-steplaw_372m_lr0.00215_bs32_803924_s1"]
COL = {"s0": "#1f77b4", "s1": "#d62728"}
fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.2), sharex="col")
info = {}
for j, cfg in enumerate(["200m", "372m"]):
    for rid in [r for r in RUNS if f"_{cfg}_" in r]:
        d = os.path.join(PUB, rid)
        l = json.load(open(os.path.join(d, "losses.json")))
        m = json.load(open(os.path.join(d, "meta.json")))
        ks = sorted(l, key=int)
        x = np.array([int(k) for k in ks[1:]]); y = np.array([l[k] for k in ks[1:]])
        g = sorted((int(k), v) for k, v in m["grad_norm_every_10"].items())
        gx = np.array([a for a, _ in g]); gy = np.array([b for _, b in g])
        sd = rid[-2:]
        axes[0][j].plot(x, y, color=COL[sd], lw=1, label=f"seed {sd[1]}")
        axes[1][j].plot(gx, gy, color=COL[sd], lw=0.6)
        runmin = np.minimum.accumulate(y)
        up = np.where(y > runmin + 0.3)[0]
        first_blow = int(x[up[0]]) if len(up) else None
        late = gx > 2000
        first_spike = int(gx[late][np.argmax(gy[late] > 5)]) if np.any(gy[late] > 5) else None
        info[rid] = {"first_eval_above_min_plus_0.3": first_blow, "first_gradnorm_gt5_after_warmup": first_spike,
                     "final": float(y[-1]), "min": float(y.min())}
    axes[0][j].set_title(f"{cfg}, lr {'2.97e-3' if cfg == '200m' else '2.15e-3'}, batch 32k tokens", fontsize=8)
    axes[0][j].set_ylim(3.4, 8)
    axes[1][j].set_yscale("log")
    axes[1][j].set_xlabel("step", fontsize=7)
    for a in axes[:, j]:
        a.tick_params(labelsize=6)
        a.spines[["top", "right"]].set_visible(False)
axes[0][0].set_ylabel("dclm_heldout loss", fontsize=7)
axes[1][0].set_ylabel("grad norm (pre-clip)", fontsize=7)
axes[0][0].legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_blowups.png"), dpi=150)
json.dump(info, open(os.path.join(OUT, "blowups.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
