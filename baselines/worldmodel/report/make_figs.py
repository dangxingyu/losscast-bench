#!/usr/bin/env python3
"""Report figures from the small result files in notes/results (runs on any machine, matplotlib only).

    python engine/report/make_figs.py --results notes/results --out notes/results/figs
fig_dev_curves.png: dev Curve MAE per NCPL source vs stage-2 epoch for the NCPL-family arms (rungs 1, 3, 4).
fig_val_bars.png:   val Curve MAE with 95% CI per source for the main predictors.
"""
import argparse, json, os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="notes/results")
ap.add_argument("--out", default="notes/results/figs")
a = ap.parse_args()
R = Path(a.results); os.makedirs(a.out, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

ARMS = [  # (label, log path, colour, linestyle)
    ("rung 1 control (NCPL param., 1.7B)", "r1_ctrl/log.jsonl", "#444444", "-"),
    ("head C, 1.7B", "e0018/r3c_rerun/log.jsonl", "#1f77b4", "-"),
    ("head C, Qwen3-8B", "e0016/r4a_8b/log.jsonl", "#d62728", "-"),
    ("head C, 1.7B LoRA", "e0018/r4c_lora17/log.jsonl", "#1f77b4", "--"),
]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
for lab, p, c, ls in ARMS:
    if not (R / p).exists():
        continue
    ev = [json.loads(l) for l in open(R / p)]
    ev = [d for d in ev if d.get("tag") == "dev" and "eval" in d]
    for ax, f in zip(axes, ("ncpl_marin", "ncpl_steplaw")):
        ax.plot([d["epoch"] for d in ev], [d["eval"]["families"][f]["cmae"] for d in ev], ls, color=c, lw=1.2,
                marker="o", ms=2.5, label=lab)
for ax, t in zip(axes, ("a  Marin dev (300M)", "b  StepLaw dev (>= 350M)")):
    ax.set_title(t, loc="left", fontsize=8); ax.set_xlabel("stage-2 epoch"); ax.set_ylim(0.015, 0.09)
axes[0].set_ylabel("dev Curve MAE (nats)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(f"{a.out}/fig_dev_curves.png", dpi=150)

BARS = json.load(open(R / "val_table.json")) if (R / "val_table.json").exists() else {}
if BARS:
    fams = ["ncpl_marin", "ncpl_steplaw"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharex=False)
    for ax, f in zip(axes, fams):
        names = [n for n in BARS if f in BARS[n]]
        ys = range(len(names))
        v = [BARS[n][f]["cmae"] for n in names]
        lo = [BARS[n][f]["cmae"] - BARS[n][f]["ci"][0] for n in names]
        hi = [BARS[n][f]["ci"][1] - BARS[n][f]["cmae"] for n in names]
        ax.barh(list(ys), v, xerr=[lo, hi], color=["#bbbbbb" if "NCPL-int" in n or "xgb" in n else "#1f77b4" for n in names],
                height=0.6, error_kw={"lw": 0.8})
        ax.set_yticks(list(ys)); ax.set_yticklabels(names if f == fams[0] else [""] * len(names), fontsize=6.5)
        ax.invert_yaxis(); ax.set_title({"ncpl_marin": "a  Marin val (415 runs, 520M-1.2B)",
                                         "ncpl_steplaw": "b  StepLaw val (694 runs, > 430M)"}[f], loc="left", fontsize=8)
        ax.set_xlabel("val Curve MAE (nats), 95% CI")
    fig.tight_layout()
    fig.savefig(f"{a.out}/fig_val_bars.png", dpi=150)
print("ok")
