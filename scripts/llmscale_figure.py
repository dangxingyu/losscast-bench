#!/usr/bin/env python3
"""Figures for the LLM-track scale-up from report.json (scripts/llmscale_report.py).

    python scripts/llmscale_figure.py --report report.json --data-dir DATA -o OUTDIR

fig_cmae.png    Curve MAE by source and size, every predictor, 95% CI, seed floor as a grey band.
fig_paired.png  Paired difference (LLM cell - NCPL-intermediate / xgboost_ultimate) per source, 95% CI.
fig_curves.png  Example targets: truth vs predictions (best, median and worst nanochat / Marin 1.2b runs).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = {"T0-opus": "#1f77b4", "T1-opus": "#6baed6", "T0-fable": "#d62728", "T1-fable": "#fc9272",
       "ncpl_intermediate": "#2ca02c", "xgboost_ultimate": "#7f7f7f", "xgboost_ultimate_kfold": "#bdbdbd",
       "nearest_trainonly": "#9467bd", "chinchilla_refit": "#8c564b"}
LABEL = {"T0-opus": "T0 Opus 5.5", "T1-opus": "T1 Opus 5.5", "T0-fable": "T0 Fable 5.2", "T1-fable": "T1 Fable 5.2",
         "ncpl_intermediate": "NCPL-intermediate", "xgboost_ultimate": "xgboost_ultimate (train-only sel.)",
         "xgboost_ultimate_kfold": "xgboost_ultimate (k-fold sel.)", "nearest_trainonly": "nearest public run",
         "chinchilla_refit": "chinchilla_refit"}
GROUPS = [("marin|32x1024", "Marin 520m"), ("marin|32x1536", "Marin 1.2b"), ("steplaw|13x1280", "StepLaw\n13x1280"),
          ("steplaw|16x2048", "StepLaw\n16x2048"), ("nanochat|18x1152", "nanochat d18"), ("nanochat|24x1536", "nanochat d24")]


def style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "figure.dpi": 130, "savefig.bbox": "tight"})


def fig_cmae(o, out):
    names = [n for n in COL if n in o["table"] and n not in ("chinchilla_refit", "nearest_trainonly")]
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(12, 3.4), sharey=False)
    for ax, (g, title) in zip(axes, GROUPS):
        rows = [(n, o["table"][n].get(g)) for n in names if o["table"][n].get(g)]
        fl = rows[0][1]["floor"] if rows else None
        for i, (n, r) in enumerate(rows):
            lo, hi = r["cmae_ci"]
            ax.errorbar(i, r["cmae"], yerr=[[r["cmae"] - lo], [hi - r["cmae"]]], fmt="o", color=COL[n], ms=4, capsize=2)
        if fl:
            ax.axhspan(0, fl["floor_cmae"], color="0.85", zorder=0, lw=0)
        ax.set_title(f"{title}\n(n={o['groups'].get(g, 0)})", fontsize=9)
        ax.set_xticks([])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Curve MAE, last 90% (nats)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[n], label=LABEL[n]) for n in names]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="0.85", label="seed floor (where measured)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Val sample (240 runs; Fable cells cover batches 0-11/12, about half), train-only public data: "
                 "Curve MAE by source and size, 95% CI over runs", fontsize=10, y=1.1)
    fig.savefig(out / "fig_cmae.png")
    plt.close(fig)


def fig_paired(o, out):
    cells = [c for c in ("T0-opus", "T0-fable", "T1-opus", "T1-fable") if c in o["table"]]
    refs = [("ncpl_intermediate", ["ncpl", "marin", "steplaw"]), ("xgboost_ultimate", ["all", "marin", "steplaw", "nanochat"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (ref, gs) in zip(axes, refs):
        y = 0
        ticks = []
        for g in gs:
            ys = []
            for c in cells:
                r = o["paired"].get(f"{c}:{ref}", {}).get(g)
                if not r:
                    continue
                d = r["cmae"]["diff"]
                lo, hi = r["cmae"].get("ci95_session", r["cmae"]["ci95"])
                ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=COL[c], ms=4, capsize=2)
                ys.append(y)
                y -= 1
            if ys:
                ticks.append((float(np.mean(ys)), {"ncpl": "Marin+StepLaw\n(macro)", "all": "all sources\n(macro)"}.get(g, g)))
            y -= 0.8
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.set_title(f"LLM cell minus {LABEL[ref]}", fontsize=9)
        ax.set_xlabel("Curve MAE difference (nats; < 0 = LLM better)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[c], label=LABEL[c]) for c in cells]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Paired differences on the same runs; 95% CI from a bootstrap over sessions (batches of 10 runs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_paired.png")
    plt.close(fig)


def fig_curves(o, data, preds_dir, out):
    """Six targets: median-error run per source for T0-opus, and the worst nanochat / Marin 1.2b runs."""
    pr = o["per_run"]
    if "T0-opus" not in pr:
        return
    picks = []
    for g, _ in (("marin|32x1024", 0), ("marin|32x1536", 0), ("steplaw|16x2048", 0), ("nanochat|24x1536", 0)):
        ids = [r for r in pr["T0-opus"] if o["meta"][r]["source"] + "|" + o["meta"][r]["size"] == g]
        if ids:
            es = sorted(ids, key=lambda r: pr["T0-opus"][r]["e"])
            picks += [es[len(es) // 2], es[-1]] if g in ("nanochat|24x1536", "marin|32x1536") else [es[len(es) // 2]]
    preds = {}
    for name, files in json.loads((preds_dir / "files.json").read_text()).items():
        d = {}
        for f in files:
            fp = preds_dir.parent / f
            obj = json.loads(gzip.open(fp, "rt").read() if f.endswith(".gz") else fp.read_text())
            for r in obj["runs"]:
                d[r["run_id"]] = {int(k): v for k, v in r["predictions"].items()}
        preds[name] = d
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, rid in zip(axes.flat, picks[:6]):
        y = {int(k): v for k, v in json.loads((data / "val" / rid / "losses.json").read_text()).items()}
        s = sorted(y)
        ax.plot(s, [y[t] for t in s], color="k", lw=1.6, label="truth")
        for n in ("T0-opus", "T0-fable", "T1-opus", "T1-fable", "ncpl_intermediate", "xgboost_ultimate"):
            if rid in preds.get(n, {}):
                p = preds[n][rid]
                ax.plot(s, [p[t] for t in s], color=COL[n], lw=1, label=LABEL[n])
        lo = min(y[t] for t in s)
        ax.set_ylim(lo - 0.15, lo + 0.9)
        m = o["meta"][rid]
        ax.set_title(f"{m['source']} {m['size']} ({m['stratum'].split('|')[0]})\nT0-opus CMAE {pr['T0-opus'][rid]['e']:.3f}", fontsize=8)
        ax.set_xlabel("step")
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_curves.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--preds-dir", default=None, help="dir with files.json {name: [paths]} for fig_curves")
    ap.add_argument("-o", "--outdir", required=True)
    a = ap.parse_args()
    style()
    o = json.loads(Path(a.report).read_text())
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig_cmae(o, out)
    fig_paired(o, out)
    if a.preds_dir:
        fig_curves(o, Path(a.data_dir), Path(a.preds_dir), out)


if __name__ == "__main__":
    main()
