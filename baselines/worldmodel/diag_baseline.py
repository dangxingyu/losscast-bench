#!/usr/bin/env python3
"""Baseline-only Curve MAE (no LLM) on dev and val for the NCPL final-size Chinchilla and the curve baseline."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm.data import load_runs, fit_chinchilla, chin, nd_of
from wm.baseline import CurveBaseline
from wm.evalutil import score_runs, summary
runs, _ = load_runs()
fams = sys.argv[1].split(",") if len(sys.argv) > 1 else None
if fams: runs = [r for r in runs if r["family"] in fams]
fit = [r for r in runs if r["split"] == "train" and not r["dev"]]
dev = [r for r in runs if r["split"] == "train" and r["dev"]]
val = [r for r in runs if r["split"] == "val"]
out = {}
P = fit_chinchilla(fit)
cb = CurveBaseline().fit(fit)
out["chin_params"] = P; out["curve_params"] = cb.P
for name, fn in (("chin_final", lambda r, s: chin(P[r["family"]], *nd_of(r))), ("curve", cb.value)):
    for sn, rs in (("dev", dev), ("val", val)):
        if not rs: continue
        pr = {r["run_id"]: {s: fn(r, s) for s in r["losses"]} for r in rs}
        out[f"{name}/{sn}"] = summary(score_runs(pr, rs))
        ex = rs[0]; T = ex["config"]["schedule"]["total_steps"]
        out[f"{name}/{sn}/example"] = {ex["run_id"]: [(s, round(fn(ex, s), 3), ex["losses"][s]) for s in sorted(ex["losses"])[:4]]}
print(json.dumps(out, indent=1)[:8000])
json.dump(out, open(os.environ.get("MK_EXEC_OUT", ".") + "/diag_baseline.json", "w"), indent=1)
