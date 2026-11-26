"""Noise references for the GPU fleet as one bar chart (public data only):
|seed0 - seed1| at the final eval for every 2-seed config (stable vs blew up), the kill+resume vs uninterrupted
difference (smoke test), and same-seed replicate differences if any exist. Output: notes/results/fig_noise.png"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"set {name}")
    return v


OUT = os.path.join(_env("LOSSCAST_WORKSPACE"), "notes/results")
summ = json.load(open(os.path.join(OUT, "gpu-steplaw_public_summary.json")))["configs"]
bars = []
for r in summ:
    if len(r["final"]) == 2:
        v = list(r["final"].values())
        blown = any(r["blew_up"].values())
        bars.append((f"{r['size']} lr {r['lr']:.2g}\nbatch {r['batch_tokens'] // 1024}k", abs(v[0] - v[1]),
                     "#d62728" if blown else "#1f77b4"))
bars.append(("s20 smoke\nkill+resume vs\nuninterrupted", 0.0008, "#7f7f7f"))
for rep in sorted(glob.glob(os.path.join(OUT, "replicates", "*"))):
    rid = os.path.basename(rep).split("__")[0]
    orig = os.path.join(_env("LOSSCAST_PUBLIC_DIR"), rid, "losses.json")
    a, b = json.load(open(orig)), json.load(open(os.path.join(rep, "losses.json")))
    k = max(a, key=int)
    bars.append((f"{rid.split('_')[2]} same seed\nre-run", abs(a[k] - b[k]), "#9467bd"))
fig, ax = plt.subplots(figsize=(6.8, 2.8))
ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars], width=0.6)
ax.set_yscale("log")
ax.set_xticks(range(len(bars)))
ax.set_xticklabels([b[0] for b in bars], fontsize=6)
ax.set_ylabel("final-loss difference (nats)", fontsize=7)
ax.tick_params(axis="y", labelsize=6)
ax.spines[["top", "right"]].set_visible(False)
for i, b in enumerate(bars):
    ax.text(i, b[1] * 1.15, f"{b[1]:.4f}" if b[1] < 0.1 else f"{b[1]:.2f}", ha="center", fontsize=6)
ax.set_title("Noise references at the final eval (dclm_heldout); blue: 2 seeds, stable; red: one or both seeds "
             "blew up; grey: resume", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_noise.png"), dpi=150)
print(len(bars), "bars")
