#!/usr/bin/env python3
"""Chinchilla (Hoffmann coefficients, no fit) packaged as a v1 submission.

Interface (EVAL_SPEC 5.2): python predict.py --requests requests.jsonl --public-data DIR --out predictions.json
"""
import argparse
import json

from losscast_bench.baselines.chinchilla import predict_batch
from losscast_bench.evaluation.requests import load_requests, predictions_on_grid, request_to_config

ap = argparse.ArgumentParser()
ap.add_argument("--requests", required=True)
ap.add_argument("--public-data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfgs = [request_to_config(r) for r in load_requests(a.requests)]
preds = predictions_on_grid(predict_batch, cfgs)
with open(a.out, "w") as f:
    json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in p.items()}} for k, p in preds.items()]}, f)
print(f"wrote {len(preds)} predictions")
