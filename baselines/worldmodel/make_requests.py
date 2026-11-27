#!/usr/bin/env python3
"""Build an eval-server style requests.jsonl (EVAL_SPEC 5.1) from public runs, for an end-to-end test of predict_wm.py.

Config is sanitized with the same allowlist as losscast_bench/evaluation/requests.py (CONFIG_ALLOW; seeds and run ids
dropped); files carry the code text; eval_steps = the logged steps. request_id = run_id here (public data only).
    python make_requests.py --split val --out requests_val.jsonl
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm.data import load_runs

CONFIG_ALLOW = ("model", "optimizer", "data", "schedule", "eval_interval", "precision", "hardware", "dp_size",
                "tp_size", "n_params", "n_params_nonembed", "n_params_total", "eval_every_tokens", "code_repo",
                "code_commit", "code_kind", "init", "notes_public")


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k.lower() not in ("seed", "run_id") and "seed" not in k.lower()}
    return v


ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val")
ap.add_argument("--out", required=True)
a = ap.parse_args()
runs, code = load_runs()
with open(a.out, "w") as f:
    for r in runs:
        if r["split"] != a.split:
            continue
        cfg = {k: strip(r["config"][k]) for k in CONFIG_ALLOW if k in r["config"]}
        f.write(json.dumps({"request_id": r["run_id"], "family": r["family"], "config": cfg,
                            "files": {fn: code[h] for fn, h in r["files"].items()},
                            "eval_steps": sorted(r["losses"])}) + "\n")
