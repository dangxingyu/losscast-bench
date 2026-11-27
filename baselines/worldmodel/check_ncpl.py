#!/usr/bin/env python3
"""Pipeline control: load the released NCPL-intermediate into wm.model and predict val with packed query blocks.

Checks (1) packed block-mask inference == one query per sequence, (2) our fp32 predictions == the harness's
NCPL-intermediate predictions (shared/results/harness/preds), (3) bf16 autocast vs fp32 on val metrics.
    python check_ncpl.py --out $MK_EXEC_OUT/check_ncpl
"""
import argparse, gzip, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer
from wm.data import load_runs, Renderer, NCPL_CHIN, nd_of, chin
from wm.model import ScalingLawForecaster, load_ncpl_checkpoint
from wm.evalutil import predict, score_runs, summary, save_preds

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="/root/cache/models/Qwen3-1.7B")
ap.add_argument("--ckpt", default="/root/cache/models/NCPL-intermediate/pytorch_model.bin")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
runs, _ = load_runs()
val = [r for r in runs if r["split"] == "val" and r["family"].startswith("ncpl")]
tok = AutoTokenizer.from_pretrained(a.base)
rend = Renderer(tok, mode="ncpl")
m = ScalingLawForecaster(a.base, dtype=torch.float32)
load_ncpl_checkpoint(m, a.ckpt)
m.cuda().eval()
resid = lambda r: (lambda s, c=chin(NCPL_CHIN[r["family"]], *nd_of(r)): c)
ref = {x["run_id"]: {int(k): v for k, v in x["predictions"].items()}
       for x in json.load(gzip.open(Path(__file__).parent / "data/ref/ncpl_intermediate_curve.json.gz"))["runs"]}
rep = {}
sub = val[::28]
p1 = predict(m, rend, sub, None, qchunk=1, amp=False, residual_fn=resid)
p64 = predict(m, rend, sub, None, qchunk=64, amp=False, residual_fn=resid)
d = [abs(p1[r][s] - p64[r][s]) for r in p1 for s in p1[r]]
dr = [abs(p64[r][s] - ref[r][s]) for r in p64 for s in p64[r]]
rep["packed_vs_single_maxabs"] = max(d); rep["packed_vs_harness_maxabs"] = max(dr); rep["packed_vs_harness_mean"] = float(np.mean(dr))
print(rep, flush=True)
for amp in (False, True):
    t0 = time.time()
    P = predict(m, rend, val, None, qchunk=64, amp=amp, residual_fn=resid)
    rep[f"time_amp{amp}"] = time.time() - t0
    rep[f"val_amp{amp}"] = summary(score_runs(P, val, n_boot=200))
    save_preds(P, f"{a.out}/val_ncpl_intermediate_amp{amp}.json.gz")
    print(amp, rep[f"time_amp{amp}"], json.dumps(rep[f"val_amp{amp}"]), flush=True)
rep["val_harness"] = summary(score_runs(ref, val, n_boot=200))
print(json.dumps(rep, indent=1))
json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)
