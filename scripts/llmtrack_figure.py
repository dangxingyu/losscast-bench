#!/usr/bin/env python3
"""Figures for the LLM-track pilot.

    python scripts/llmtrack_figure.py --scores <dir>/scores.json --pred name=path[,path] ... -o <dir>/fig

fig_curves.png: true curve and predictions for 6 targets (2 per source), last 90% of training.
fig_cmae.png:   macro Curve MAE per predictor with 95% bootstrap CI (log x).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#7f7f7f"]


def load(paths):
    out = {}
    for p in paths.split(","):
        d = json.loads(Path(p).read_text())
        for r in d["runs"] if isinstance(d, dict) else d:
            out[r["run_id"]] = {int(k): v for k, v in r["predictions"].items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--pred", action="append", default=[])
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("-o", "--outdir", required=True)
    a = ap.parse_args()
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    sc = json.loads(Path(a.scores).read_text())
    preds = {n: load(p) for n, p in (s.split("=", 1) for s in a.pred)}
    ids = a.targets or []
    if not ids:
        by = {}
        for r in sc["targets"]:
            by.setdefault(r.split("_")[0] + r.split("_")[1] if r.startswith("ncpl") else "nanochat", []).append(r)
        for k in sorted(by):
            ids += sorted(by[k])[:2]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, rid in zip(axes.flat, ids):
        cfg = json.loads((REPO / "data/val" / rid / "config.json").read_text())
        y = {int(k): v for k, v in json.loads((REPO / "data/val" / rid / "losses.json").read_text()).items()}
        T = cfg["schedule"]["total_steps"]
        st = [s for s in sorted(y) if s >= 0.1 * T]
        ax.plot(st, [y[s] for s in st], color="black", lw=2.2, label="true")
        for (n, p), c in zip(preds.items(), COLORS):
            ax.plot(st, [p[rid][s] for s in st], color=c, lw=1.2, label=n)
        ax.set_title(rid if len(rid) < 48 else rid[:45] + "...", fontsize=8)
        ax.set_xlabel("step", fontsize=8)
        ax.tick_params(labelsize=7)
        lo = min(y[s] for s in st)
        ax.set_ylim(lo - 0.05, y[st[0]] + 0.15)
    axes.flat[0].set_ylabel("loss (nats)", fontsize=8)
    axes.flat[3].set_ylabel("loss (nats)", fontsize=8)
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Val targets, last 90% of training: true curve (black) vs predictions", fontsize=10)
    fig.tight_layout()
    fig.savefig(od / "fig_curves.png", dpi=110)

    res = [(n, r) for n, r in sc["predictors"].items() if r.get("valid")]
    res.sort(key=lambda x: x[1]["macro"]["metrics"]["cmae"])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(res) + 1.2))
    for i, (n, r) in enumerate(res):
        m, ci = r["macro"]["metrics"]["cmae"], r["macro"]["ci95"]["cmae"]
        ax.errorbar(m, i, xerr=[[m - ci[0]], [ci[1] - m]], fmt="o", color="black", capsize=3)
        ax.text(ci[1] * 1.08, i, f"{m:.4f}", va="center", fontsize=8)
    ax.set_yticks(range(len(res)), [n for n, _ in res], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("macro Curve MAE over last 90% (nats, log scale), 95% bootstrap CI", fontsize=8)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(od / "fig_cmae.png", dpi=110)
    print(od)


if __name__ == "__main__":
    main()
