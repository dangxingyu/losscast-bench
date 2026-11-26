#!/usr/bin/env python3
"""Robustness of the train-only selection: choose xgboost_ultimate's blend/correction by grouped 5-fold CV on
train (groups = source x size x optimizer, so held-out folds contain unseen groups) instead of the size-extrapolation
split, and report what it picks and the resulting val Curve MAE.

Run on a compute node (CPU, ~4 min on 12 cores):  python scripts/retrain_ultimate_kfold.py --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=str(__import__("pathlib").Path(__file__).resolve().parent.parent))
ap.add_argument("--out", required=True)
ap.add_argument("--folds", type=int, default=5)
a = ap.parse_args()
sys.path.insert(0, a.repo)
sys.path.insert(0, a.repo + "/scripts")
import retrain_baselines as RB  # noqa: E402
from losscast_bench.evaluation import source_of, targets_from_split  # noqa: E402

tr_c, tr_g = RB.load_with_n("train")
va_c, va_g = RB.load_with_n("val")
tr_t, va_t = targets_from_split("train"), targets_from_split("val")
gmap = {g.run_id: g for g in tr_g}


def group(c):
    src = source_of(c.run_id)
    if src == "nanochat":  # one optimizer, two depths: split further by token budget
        return (src, c.model.n_layers, int(round(np.log2(max(c.data.tokens_total, 1)))), c.optimizer.name)
    n = getattr(c, "_n_params", None)
    return (src, round(float(n) / 1e7) if n else c.model.n_layers, c.optimizer.name)


groups = sorted({group(c) for c in tr_c})
rng = np.random.default_rng(0)
fold_of = {}
for src in sorted({g[0] for g in groups}):  # round-robin within each source so every fold keeps every source
    gs = [g for g in groups if g[0] == src]
    for i, j in enumerate(rng.permutation(len(gs))):
        fold_of[gs[j]] = i % a.folds
print("groups per source", {s: sum(1 for g in groups if g[0] == s) for s in sorted({g[0] for g in groups})}, flush=True)
oof = {}
for k in range(a.folds):
    fit_c = [c for c in tr_c if fold_of[group(c)] != k]
    ho_c = [c for c in tr_c if fold_of[group(c)] == k]
    heads = RB.ultimate_heads(fit_c, [gmap[c.run_id] for c in fit_c], RB.on_grid(ho_c, tr_t))
    for key in ("marin_cat", "marin_pca", "steplaw_cat", "steplaw_pca", "nano_xgb", "nano_corr"):
        if key in heads:
            oof.setdefault(key, {}).update(heads[key])
    print("fold", k, "held-out runs", len(ho_c), flush=True)

cand = []
t_ncpl = {k: t for k, t in tr_t.items() if t.family != "nanochat"}
t_nano = {k: t for k, t in tr_t.items() if t.family == "nanochat"}
for wm in RB.W_GRID:
    r = RB.v1(RB.ultimate_combine(oof, wm, 0.0, RB.NANO_GRID[0]), t_ncpl, subset=True)
    cand.append({"param": "marin_cat_weight", "value": wm, "cv_cmae": RB.cmae(r, "ncpl_marin")})
for ws in RB.W_GRID:
    r = RB.v1(RB.ultimate_combine(oof, 0.0, ws, RB.NANO_GRID[0]), t_ncpl, subset=True)
    cand.append({"param": "steplaw_cat_weight", "value": ws, "cv_cmae": RB.cmae(r, "ncpl_steplaw")})
for nz in RB.NANO_GRID:
    r = RB.v1(RB.ultimate_combine(oof, 0.0, 0.0, nz), t_nano, subset=True)
    cand.append({"param": "nanochat_alpha_const_power", "value": list(nz), "cv_cmae": RB.cmae(r, "nanochat")})
best = {p: min([c for c in cand if c["param"] == p], key=lambda c: c["cv_cmae"])["value"]
        for p in ("marin_cat_weight", "steplaw_cat_weight", "nanochat_alpha_const_power")}
print("kfold selected", best, flush=True)
heads_full = RB.ultimate_heads(tr_c, tr_g, RB.on_grid(va_c, va_t))
preds = RB.ultimate_combine(heads_full, best["marin_cat_weight"], best["steplaw_cat_weight"],
                            tuple(best["nanochat_alpha_const_power"]))
res = RB.v1(preds, va_t, n_boot=2000)
light = {k: v for k, v in res.items() if k != "per_config"}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "kfold_selection.json").write_text(json.dumps({"n_groups": len(groups), "candidates": cand, "selected": best,
                                                      "val_v1": light}, indent=1))
print("val", {f: round(v["metrics"]["cmae"], 4) for f, v in light["families"].items()},
      "macro", round(light["macro"]["metrics"]["cmae"], 4))
