#!/usr/bin/env python3
"""Per-family error breakdown of prediction files: Curve MAE, median, stable vs diverged split, signed bias.

Diverged = final logged loss > 5 nats (fleet Sobol designs reach unstable learning rates). Paired differences
(A - B, 2,000 bootstrap resamples over runs) on the stable runs of each family for every --pair.
    python analyze.py --split dev --pred A=/root/wm_out/x/dev_preds_best.json.gz --pred B=... [--pair A:B] --out t.json
"""
import argparse, gzip, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm.data import load_runs

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--pred", action="append", default=[])
ap.add_argument("--pair", action="append", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load(p):
    o = json.load(gzip.open(p) if p.endswith(".gz") else open(p))
    return {x["run_id"]: {int(k): float(v) for k, v in x["predictions"].items()} for x in o["runs"]}


runs, _ = load_runs()
runs = [r for r in runs if (r["split"] == "train" and r["dev"])] if a.split == "dev" else [r for r in runs if r["split"] == a.split]
P = {k: load(v) for k, v in (s.split("=", 1) for s in a.pred)}


def per_run(pr, r):
    T = r["config"]["schedule"].get("total_steps") or max(r["losses"])
    st = [s for s in sorted(r["losses"]) if s >= 0.1 * T]
    d = np.array([pr[s] - r["losses"][s] for s in st])
    return float(np.mean(np.abs(d))), float(np.mean(d))


out = {"tables": {}, "pairs": {}}
for name, pr in P.items():
    tab = {}
    for f in sorted({r["family"] for r in runs}):
        rs = [r for r in runs if r["family"] == f and r["run_id"] in pr]
        if not rs:
            continue
        e = np.array([per_run(pr[r["run_id"]], r) for r in rs])
        div = np.array([r["losses"][max(r["losses"])] > 5 for r in rs])
        tab[f] = {"n": len(rs), "cmae": e[:, 0].mean(), "median": float(np.median(e[:, 0])), "bias": e[:, 1].mean(),
                  "n_div": int(div.sum()), "cmae_stable": e[~div, 0].mean() if (~div).any() else None,
                  "bias_stable": e[~div, 1].mean() if (~div).any() else None,
                  "cmae_div": e[div, 0].mean() if div.any() else None}
    out["tables"][name] = tab
    print(f"== {name}")
    for f, t in tab.items():
        print(f"  {f:14s} n={t['n']:4d} cmae={t['cmae']:.4f} med={t['median']:.4f} bias={t['bias']:+.4f} "
              f"stable={t['cmae_stable'] if t['cmae_stable'] is None else round(t['cmae_stable'], 4)} "
              f"(bias {t['bias_stable'] if t['bias_stable'] is None else round(t['bias_stable'], 4)}) n_div={t['n_div']} "
              f"div={t['cmae_div'] if t['cmae_div'] is None else round(t['cmae_div'], 3)}")
rng = np.random.default_rng(0)
for pr in a.pair:
    A, B = pr.split(":")
    res = {}
    for f in sorted({r["family"] for r in runs}):
        rs = [r for r in runs if r["family"] == f and r["run_id"] in P[A] and r["run_id"] in P[B]
              and r["losses"][max(r["losses"])] <= 5]
        if len(rs) < 3:
            continue
        d = np.array([per_run(P[A][r["run_id"]], r)[0] - per_run(P[B][r["run_id"]], r)[0] for r in rs])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[f] = {"n_stable": len(rs), "diff": float(d.mean()), "ci95": [float(lo), float(hi)],
                  "verdict": "A better" if hi < 0 else ("B better" if lo > 0 else "not distinguishable")}
    out["pairs"][pr] = res
    print(f"== {A} - {B} (stable runs, Curve MAE)")
    for f, v in res.items():
        print(f"  {f:14s} n={v['n_stable']:4d} {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {v['verdict']}")
json.dump(out, open(a.out, "w"), indent=1, default=float)
