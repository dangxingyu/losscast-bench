#!/usr/bin/env python3
"""Fit the test-time versions of the baselines (EVAL_SPEC 4.1): settings frozen from the train-only selection,
refit on train + val, saved to a directory, then used to answer requests.jsonl.

    python scripts/fit_final_baselines.py fit --out DIR [--selection OUT_OF_retrain_baselines]
    python scripts/fit_final_baselines.py predict --model-dir DIR --method xgboost_ultimate \
        --requests requests.jsonl --out predictions.json

Methods: chinchilla_refit (coefficients JSON), xgboost_ultimate (heads pickled; blend/correction from the
train-only selection: Marin and StepLaw pure PCA, no nanochat correction, unless --selection points elsewhere).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losscast_bench.data import load_split  # noqa: E402
from losscast_bench.evaluation.requests import load_requests, predictions_on_grid, request_to_config  # noqa: E402

DEFAULT_SEL = {"marin_cat_weight": 0.0, "steplaw_cat_weight": 0.0, "nanochat_alpha_const_power": [0.0, 0.0, 3]}


def fit(out: Path, selection: dict):
    from losscast_bench.baselines import xgboost_ultimate as U
    from losscast_bench.baselines.chinchilla_refit import ChinchillaRefitPredictor
    out.mkdir(parents=True, exist_ok=True)
    tr_c, tr_g = load_split("train")
    va_c, va_g = load_split("val")
    cfgs, gts = tr_c + va_c, tr_g + va_g
    cr = ChinchillaRefitPredictor().fit_from(cfgs, gts)
    (out / "chinchilla_refit.json").write_text(json.dumps(cr.fit.__dict__))
    wm, ws = selection["marin_cat_weight"], selection["steplaw_cat_weight"]
    m = U.XGBoostUltimatePredictor(marin_blend=(wm, 1 - wm), steplaw_blend=(ws, 1 - ws)).fit(cfgs, gts)
    with open(out / "xgboost_ultimate.pkl", "wb") as f:
        pickle.dump({"model": m, "selection": selection}, f)
    (out / "fit_info.json").write_text(json.dumps({"n_runs": len(cfgs), "selection": selection,
                                                   "data": "train + val"}))
    print("fit on", len(cfgs), "runs; saved to", out)


def _base_predict(model_dir: Path, method: str, cfgs):
    if method == "chinchilla_refit":
        from losscast_bench.baselines.chinchilla_refit import ChinchillaFit, ChinchillaRefitPredictor
        m = ChinchillaRefitPredictor(fit=ChinchillaFit(**json.loads((model_dir / "chinchilla_refit.json").read_text())))
        return predictions_on_grid(m.predict_batch, cfgs)
    if method == "xgboost_ultimate":
        from losscast_bench.baselines import xgboost_ultimate as U
        blob = pickle.load(open(model_dir / "xgboost_ultimate.pkl", "rb"))
        m, sel = blob["model"], blob["selection"]
        a, k, pw = sel["nanochat_alpha_const_power"]
        U._NANOCHAT_CHIN_ALPHA, U._NANOCHAT_CHIN_CONSTANT, U._NANOCHAT_STEP_POWER = a, k, pw
        return predictions_on_grid(m.predict_batch, cfgs)
    raise SystemExit(f"unknown method {method}")


def calibrate(model_dir: Path, method: str, calib_dirs: list[Path], out: Path):
    """Per-family level offset from a family's PUBLIC calibration runs (EVAL_SPEC 2.2): offset = median over runs of
    mean(truth - prediction) over the last 90% of training. Median, so one diverged calibration run does not move it."""
    import numpy as np
    from losscast_bench.evaluation.requests import config_with_steps
    from losscast_bench.evaluation.v1 import Target
    from losscast_bench.schema import RunConfig
    by_fam: dict = {}
    for d in sorted(p for c in calib_dirs for p in Path(c).iterdir() if (p / "config.json").exists()):
        raw = json.loads((d / "config.json").read_text())
        losses = {int(k): float(v) for k, v in json.loads((d / "losses.json").read_text()).items()}
        fam = raw.get("family")
        if not fam:
            continue
        t = Target(d.name, fam, raw["schedule"]["total_steps"], [losses])
        cfg = config_with_steps(RunConfig.from_dict(raw), t.steps)
        p = _base_predict(model_dir, method, [cfg])[cfg.run_id]
        by_fam.setdefault(fam, []).append(float(np.mean([losses[s] - p[s] for s in t.tail_steps])))
    offsets = {f: {"offset": float(np.median(v)), "n_runs": len(v), "residuals": [round(x, 4) for x in v]}
               for f, v in by_fam.items()}
    out.write_text(json.dumps(offsets, indent=1))
    print(json.dumps({f: (round(o["offset"], 4), o["n_runs"]) for f, o in offsets.items()}))


def predict(model_dir: Path, method: str, requests: Path, out: Path, offsets: Path = None):
    reqs = load_requests(requests)
    cfgs = [request_to_config(r) for r in reqs]
    if offsets:
        off = {f: o["offset"] for f, o in json.loads(Path(offsets).read_text()).items()}
        base = _base_predict(model_dir, method, cfgs)
        fam = {r["request_id"]: r["family"] for r in reqs}
        preds = {k: {s: v + off.get(fam[k], 0.0) for s, v in p.items()} for k, p in base.items()}
        with open(out, "w") as f:
            json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}}
                                for k, p in preds.items()]}, f)
        print("wrote", len(preds), "calibrated predictions; offsets", off)
        return
    if method == "chinchilla_refit":
        from losscast_bench.baselines.chinchilla_refit import ChinchillaFit, ChinchillaRefitPredictor
        m = ChinchillaRefitPredictor(fit=ChinchillaFit(**json.loads((model_dir / "chinchilla_refit.json").read_text())))
        preds = predictions_on_grid(m.predict_batch, cfgs)
    elif method == "xgboost_ultimate":
        from losscast_bench.baselines import xgboost_ultimate as U
        blob = pickle.load(open(model_dir / "xgboost_ultimate.pkl", "rb"))
        m, sel = blob["model"], blob["selection"]
        a, k, pw = sel["nanochat_alpha_const_power"]
        U._NANOCHAT_CHIN_ALPHA, U._NANOCHAT_CHIN_CONSTANT, U._NANOCHAT_STEP_POWER = a, k, pw
        preds = predictions_on_grid(m.predict_batch, cfgs)
    else:
        raise SystemExit(f"unknown method {method}")
    with open(out, "w") as f:
        json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}} for k, p in preds.items()]}, f)
    print("wrote", len(preds), "predictions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", required=True)
    f.add_argument("--selection", default=None, help="xgboost_ultimate/selection.json from retrain_baselines.py")
    p = sub.add_parser("predict")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--offsets", default=None, help="per-family offsets from `calibrate`")
    c = sub.add_parser("calibrate")
    c.add_argument("--model-dir", required=True)
    c.add_argument("--method", required=True)
    c.add_argument("--calib", nargs="+", required=True, help="dirs of public calibration runs (config.family set)")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "fit":
        sel = json.loads(Path(a.selection).read_text())["selected"] if a.selection else DEFAULT_SEL
        fit(Path(a.out), sel)
    elif a.cmd == "calibrate":
        calibrate(Path(a.model_dir), a.method, [Path(x) for x in a.calib], Path(a.out))
    else:
        predict(Path(a.model_dir), a.method, Path(a.requests), Path(a.out), Path(a.offsets) if a.offsets else None)
