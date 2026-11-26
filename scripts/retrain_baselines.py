#!/usr/bin/env python3
"""Retrain the v0 baselines with TRAIN-ONLY model selection and score them on val with the v1 metrics.

EVAL_SPEC 4.1 / section 1. Protocol (fixed before looking at val):
  * internal split of `train` that mimics the val shift (val = larger models than train, per source):
        select = ncpl_marin 300M runs | ncpl_steplaw 372M runs | nanochat d12 runs ;  fit = the rest of train
  * every hyper-parameter / blend / correction choice is made by v1 Curve MAE on `select` (macro over the three
    sources for global methods, per source for per-source choices), after fitting on `fit`;
  * the chosen setting is refit on all of `train` and predicts val on the scored grid T_c (the checkpoints in
    losses.json, which differ from the config grid for nanochat and some Marin runs);
  * val is touched once, for the final numbers.
The candidate grids always contain the v0 default, so "selected = default" is possible. Note that v0 feature
engineering and the defaults themselves were developed while looking at val; this protocol removes the val-tuned
choices we can identify (blends, routing, nanochat correction constants, hyper-parameters) but not that history.

    python scripts/retrain_baselines.py --out results/baselines_v1 [--methods chinchilla,xgboost_v2,...]
       [--ncpl-processed /path/to/Configuration-to-Performance-Scaling-Law/processed_data]

Writes <out>/<method>/{selection.json, val_preds.json.gz, val_v1.json} and <out>/summary.json.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losscast_bench.data import load_split  # noqa: E402
from losscast_bench.evaluation import SubmissionError, score, source_of, spearman, targets_from_split  # noqa: E402
from losscast_bench.evaluation.requests import config_with_steps, predictions_on_grid  # noqa: E402


# ── internal split ───────────────────────────────────────────────────────────

def is_select(cfg) -> bool:
    src = source_of(cfg.run_id)
    n = getattr(cfg, "_n_params", None)
    if src == "ncpl_marin":
        return n is not None and n >= 250e6
    if src == "ncpl_steplaw":
        return n is not None and n >= 350e6
    if src == "nanochat":
        return cfg.model.n_layers >= 12
    raise ValueError(src)


def load_with_n(split):
    cfgs, gts = load_split(split)
    raw = {}
    base = Path(__file__).resolve().parent.parent / "data" / split
    for c in cfgs:
        with open(base / c.run_id / "config.json") as f:
            raw[c.run_id] = json.load(f).get("n_params")
        c._n_params = raw[c.run_id]
    return cfgs, gts


def on_grid(cfgs, targets):
    return [config_with_steps(c, targets[c.run_id].steps) for c in cfgs if c.run_id in targets]


def v1(preds, targets, n_boot=0, subset=False):
    """subset=True: score only the configs in ``targets`` (per-source choices); otherwise fail-closed as is."""
    if subset:
        preds = {k: v for k, v in preds.items() if k in targets}
    try:
        return score(preds, targets, n_boot=n_boot)
    except SubmissionError as e:
        return {"rejected": e.errors[:20]}


def cmae(res, family=None):
    if "rejected" in res:
        return math.inf
    if family:
        return res["families"][family]["metrics"]["cmae"]
    return res["macro"]["metrics"]["cmae"]


# ── method registry: name -> (candidates, fit_predict) ──────────────────────

def _fit_predict_factory(name, hp):
    """Return f(fit_cfgs, fit_gts, pred_cfgs) -> {run_id: {step: v}}."""
    def f(fc, fg, pc):
        if name == "chinchilla":
            from losscast_bench.baselines.chinchilla import predict_batch
            return predictions_on_grid(predict_batch, pc)
        if name == "chinchilla_refit":
            from losscast_bench.baselines.chinchilla_refit import ChinchillaRefitPredictor
            m = ChinchillaRefitPredictor().fit_from(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "xgboost":
            from losscast_bench.baselines.xgboost_baseline import XGBoostPredictor
            m = XGBoostPredictor(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "xgboost_v2":
            from losscast_bench.baselines.xgboost_v2 import XGBoostPredictorV2
            m = XGBoostPredictorV2(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "pca_xgboost":
            from losscast_bench.baselines.pca_xgboost import PCAXGBoostPredictor
            m = PCAXGBoostPredictor(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "two_stage":
            from losscast_bench.baselines.two_stage import TwoStagePredictor
            m = TwoStagePredictor(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "xgboost_ensemble":
            from losscast_bench.baselines.xgboost_ensemble import XGBoostEnsemblePredictor
            m = XGBoostEnsemblePredictor(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        if name == "mlp":
            from losscast_bench.baselines.mlp_baseline import MLPPredictor
            m = MLPPredictor(**hp).fit(fc, fg)
            return predictions_on_grid(m.predict_batch, pc)
        raise KeyError(name)
    return f


GBT_GRID = [dict(n_estimators=600, max_depth=8), dict(n_estimators=300, max_depth=6),
            dict(n_estimators=1200, max_depth=6), dict(n_estimators=600, max_depth=10)]
GRIDS = {
    "chinchilla": [{}],
    "chinchilla_refit": [{}],
    "xgboost": GBT_GRID,
    "xgboost_v2": GBT_GRID,
    "pca_xgboost": [dict(n_components=8), dict(n_components=4), dict(n_components=12)],
    "two_stage": [{}],
    "xgboost_ensemble": [{}],
    "mlp": [{}],
}


# ── xgboost_ultimate: heads fit once, blend/correction chosen on `select` ───

def ultimate_heads(fc, fg, pc):
    """Fit all heads of xgboost_ultimate; return per-head predictions on pc + the nanochat correction terms."""
    from losscast_bench.baselines import xgboost_ultimate as U
    m = U.XGBoostUltimatePredictor(marin_blend=(1.0, 1.0), steplaw_blend=(1.0, 1.0)).fit(fc, fg)
    by_src = {"ncpl_marin": [], "ncpl_steplaw": [], "nanochat": []}
    for c in pc:
        by_src[source_of(c.run_id)].append(c)
    heads = {}
    if by_src["ncpl_marin"]:
        heads["marin_cat"] = predictions_on_grid(m._marin_cat.predict_batch, by_src["ncpl_marin"])
        heads["marin_pca"] = predictions_on_grid(m._marin_pca.predict_batch, by_src["ncpl_marin"])
    if by_src["ncpl_steplaw"]:
        heads["steplaw_cat"] = predictions_on_grid(m._steplaw_cat.predict_batch, by_src["ncpl_steplaw"])
        heads["steplaw_pca"] = predictions_on_grid(m._steplaw_pca.predict_batch, by_src["ncpl_steplaw"])
    if by_src["nanochat"]:
        heads["nano_xgb"] = predictions_on_grid(m._nanochat_xgb.predict_batch, by_src["nanochat"])
        # correction pieces: raw chinchilla delta and step fraction (alpha/const/power applied later)
        corr = {}
        for c in by_src["nanochat"]:
            d = {}
            for s in c.eval_steps:
                if m._nanochat_max_n <= 0 or s == 0:
                    d[s] = (0.0, 0.0)
                    continue
                n = c.model.n_params_approx
                total = max(int(c.schedule.total_steps or 1), 1)
                frac = s / total
                dd = max(max(frac * c.data.tokens_total, 1.0), m._nanochat_min_d / 10.0)
                delta = U.chinchilla_loss(n, dd) - U.chinchilla_loss(min(n, m._nanochat_max_n), max(dd, m._nanochat_min_d))
                d[s] = (delta, frac)
            corr[c.run_id] = d
        heads["nano_corr"] = corr
    return heads


def ultimate_combine(heads, w_marin, w_steplaw, nano):
    """w_* = CatBoost weight (PCA weight = 1 - w). nano = (alpha, constant, power)."""
    out = {}
    for src, w in (("marin", w_marin), ("steplaw", w_steplaw)):
        if f"{src}_cat" not in heads:
            continue
        for rid, cat in heads[f"{src}_cat"].items():
            pca = heads[f"{src}_pca"][rid]
            out[rid] = {s: w * cat[s] + (1 - w) * pca[s] for s in cat}
    if "nano_xgb" in heads:
        a, k, pw = nano
        for rid, raw in heads["nano_xgb"].items():
            corr = heads["nano_corr"][rid]
            out[rid] = {s: v + a * (k + corr[s][0]) * (corr[s][1] ** pw) if corr[s][1] > 0 else v
                        for s, v in raw.items()}
    return out


W_GRID = [0.0, 0.25, 0.5, 0.65, 0.75, 1.0]
NANO_GRID = [(0.0, 0.0, 3)] + [(a, k, p) for a in (0.25, 0.49, 0.75) for k in (-0.04, 0.0) for p in (1, 3)]


# ── NCPL Table-1 columns against NCPL's own final labels ───────────────────

def table1(preds, targets, ncpl_labels):
    out = {}
    for fam, src in (("ncpl_marin", "marin"), ("ncpl_steplaw", "steplaw")):
        ids = [k for k, t in targets.items() if t.family == fam and k in preds]
        if not ids:
            continue
        p = np.array([preds[k][max(targets[k].steps)] for k in ids])
        if ncpl_labels:
            y = np.array([ncpl_labels.get(k, np.nan) for k in ids])
        else:
            y = np.array([targets[k].mean_curve([max(targets[k].steps)])[0] for k in ids])
        ok = np.isfinite(y)
        e = p[ok] - y[ok]
        out[src] = {"n": int(ok.sum()), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                    "rho": spearman(p[ok], y[ok]), "label": "ncpl_final_loss" if ncpl_labels else "losses.json final"}
    return out


def load_ncpl_labels(processed_dir):
    if not processed_dir:
        return None
    lab = {}
    for src in ("marin", "steplaw"):
        with open(Path(processed_dir) / f"{src}_processed_data.json") as f:
            for e in json.load(f):
                lab[f"ncpl_{src}_{e['name']}"] = e["final_loss"]
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="chinchilla,chinchilla_refit,xgboost,xgboost_v2,pca_xgboost,xgboost_ultimate,"
                                        "two_stage,xgboost_ensemble,mlp")
    ap.add_argument("--ncpl-processed", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_c, tr_g = load_with_n("train")
    va_c, va_g = load_with_n("val")
    tr_t = targets_from_split("train")
    va_t = targets_from_split("val")
    fit_c = [c for c in tr_c if not is_select(c)]
    sel_c = [c for c in tr_c if is_select(c)]
    gmap = {g.run_id: g for g in tr_g}
    fit_g = [gmap[c.run_id] for c in fit_c]
    sel_t = {c.run_id: tr_t[c.run_id] for c in sel_c}
    sel_grid = on_grid(sel_c, tr_t)
    val_grid = on_grid(va_c, va_t)
    ncpl_labels = load_ncpl_labels(a.ncpl_processed)
    split_info = {"fit": len(fit_c), "select": len(sel_c),
                  "select_by_family": {f: sum(1 for t in sel_t.values() if t.family == f)
                                       for f in sorted({t.family for t in sel_t.values()})}}
    print("internal split", split_info, f"{time.time()-t0:.0f}s", flush=True)
    summary = {"protocol": __doc__, "internal_split": split_info, "methods": {}}
    sp = out / "summary.json"
    if sp.exists():
        summary["methods"] = json.loads(sp.read_text()).get("methods", {})

    for name in a.methods.split(","):
        md = out / name
        md.mkdir(exist_ok=True)
        t1 = time.time()
        print(f"== {name}", flush=True)
        if name == "xgboost_ultimate":
            heads = ultimate_heads(fit_c, fit_g, sel_grid)
            cand = []
            for wm in W_GRID:
                r = v1(ultimate_combine(heads, wm, 0.0, NANO_GRID[0]), {k: t for k, t in sel_t.items() if t.family != "nanochat"}, subset=True)
                cand.append({"param": "marin_cat_weight", "value": wm, "select_cmae": cmae(r, "ncpl_marin"), "rejected": r.get("rejected", [])[:2]})
            for ws in W_GRID:
                r = v1(ultimate_combine(heads, 0.0, ws, NANO_GRID[0]), {k: t for k, t in sel_t.items() if t.family != "nanochat"}, subset=True)
                cand.append({"param": "steplaw_cat_weight", "value": ws, "select_cmae": cmae(r, "ncpl_steplaw")})
            for nz in NANO_GRID:
                r = v1(ultimate_combine(heads, 0.0, 0.0, nz), {k: t for k, t in sel_t.items() if t.family == "nanochat"}, subset=True)
                cand.append({"param": "nanochat_alpha_const_power", "value": list(nz), "select_cmae": cmae(r, "nanochat")})
            best = {}
            for p in ("marin_cat_weight", "steplaw_cat_weight", "nanochat_alpha_const_power"):
                cs = [c for c in cand if c["param"] == p]
                if all(not math.isfinite(c["select_cmae"]) for c in cs):
                    raise RuntimeError(f"no valid candidate for {p}: {cs[0]}")
                best[p] = min(cs, key=lambda c: c["select_cmae"])["value"]
            print("  selected", best, flush=True)
            heads_full = ultimate_heads(tr_c, tr_g, val_grid)
            preds = ultimate_combine(heads_full, best["marin_cat_weight"], best["steplaw_cat_weight"],
                                     tuple(best["nanochat_alpha_const_power"]))
            v0preds = ultimate_combine(heads_full, 0.65, 0.0, (0.49, -0.04, 3))
            sel = {"candidates": cand, "selected": best,
                   "v0_settings": {"marin_cat_weight": 0.65, "steplaw_cat_weight": 0.0,
                                   "nanochat_alpha_const_power": [0.49, -0.04, 3]}}
            r0 = v1(v0preds, va_t, n_boot=a.n_boot)
            (md / "val_v1_v0settings.json").write_text(json.dumps({k: v for k, v in r0.items() if k != "per_config"}, indent=1))
            with gzip.open(md / "val_preds_v0settings.json.gz", "wt") as f:
                json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}} for k, p in v0preds.items()]}, f)
        else:
            cand = []
            for hp in GRIDS[name]:
                if len(GRIDS[name]) == 1:
                    cand.append({"hp": hp, "select_cmae": None, "note": "no hyper-parameters searched"})
                    continue
                try:
                    p = _fit_predict_factory(name, hp)(fit_c, fit_g, sel_grid)
                    r = v1(p, sel_t)
                    c = {"hp": hp, "select_cmae": cmae(r),
                         "select_by_family": {f: cmae(r, f) for f in r.get("families", {})}}
                except Exception as e:  # noqa: BLE001
                    c = {"hp": hp, "select_cmae": math.inf, "error": repr(e)[:300]}
                cand.append(c)
                print("  cand", c, flush=True)
            best_hp = min(cand, key=lambda c: c["select_cmae"] if c["select_cmae"] is not None else 0)["hp"]
            sel = {"candidates": cand, "selected": best_hp}
            preds = _fit_predict_factory(name, best_hp)(tr_c, tr_g, val_grid)
        res = v1(preds, va_t, n_boot=a.n_boot)
        res_light = {k: v for k, v in res.items() if k != "per_config"}
        t1c = table1(preds, va_t, ncpl_labels)
        (md / "selection.json").write_text(json.dumps(sel, indent=1, default=str))
        (md / "val_v1.json").write_text(json.dumps(res_light, indent=1))
        with gzip.open(md / "val_preds.json.gz", "wt") as f:
            json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}} for k, p in preds.items()]}, f)
        summary["methods"][name] = {"selected": sel["selected"], "val_v1": res_light, "table1": t1c,
                                    "seconds": round(time.time() - t1, 1)}
        sp.write_text(json.dumps(summary, indent=1, default=str))
        if "rejected" in res:
            print("  VAL REJECTED", res["rejected"][:3], flush=True)
        else:
            print("  val", {f: round(v["metrics"]["cmae"], 4) for f, v in res["families"].items()},
                  "macro", round(res["macro"]["metrics"]["cmae"], 4), "table1", t1c, f"{time.time()-t1:.0f}s", flush=True)
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
