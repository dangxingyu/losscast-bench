#!/usr/bin/env python3
"""chinchilla_refit packaged as a v1 submission: L = E + A/N^alpha + B/D^beta with coefficients fit on train+val
(scripts/fit_final_baselines.py fit), stored next to this file.

Interface (EVAL_SPEC 5.2): python predict.py --requests requests.jsonl --public-data DIR --out predictions.json
"""
import argparse
import json
from pathlib import Path

from losscast_bench.baselines.chinchilla_refit import ChinchillaFit, ChinchillaRefitPredictor
from losscast_bench.evaluation.requests import load_requests, predictions_on_grid, request_to_config

ap = argparse.ArgumentParser()
ap.add_argument("--requests", required=True)
ap.add_argument("--public-data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
coef = json.loads((Path(__file__).resolve().parent / "coefficients.json").read_text())
m = ChinchillaRefitPredictor(fit=ChinchillaFit(**coef))
cfgs = [request_to_config(r) for r in load_requests(a.requests)]
preds = predictions_on_grid(m.predict_batch, cfgs)
with open(a.out, "w") as f:
    json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}} for k, p in preds.items()]}, f)
print(f"wrote {len(preds)} predictions")
