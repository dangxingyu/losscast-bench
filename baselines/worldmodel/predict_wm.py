#!/usr/bin/env python3
"""Eval-server entry point for the world model (EVAL_SPEC 5.1): requests.jsonl -> predictions.json.

    python predict_wm.py --requests requests.jsonl --out predictions.json --ckpt /root/ckpt_NAME.pt \
        [--base /root/cache/models/Qwen3-1.7B]

The checkpoint comes from `train_wm.py ... --refit --save-ckpt` (or --no-dev); its sidecar /root/ckpt_NAME.json holds
the training arguments (input mode, query, baseline) and the per-family baseline constants fit on train, so no
public data is needed at prediction time. Needs a GPU (it is a trusted baseline like NCPL, outside the CPU sandbox).
A family never seen in training is mapped to the seen family with the same pipeline (tokenizer + eval set); the model
then sees (and its baseline uses) that family's name. Requests that cannot be mapped are skipped and listed, so the
submission fails closed unless the request set is restricted.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer
from wm.data import Renderer, chin, nd_of
from wm.baseline import CurveBaseline
from wm.model import ScalingLawForecaster
from wm.evalutil import predict
from lcb.ncpl_convert import to_ncpl

ap = argparse.ArgumentParser()
ap.add_argument("--requests", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--base", default=None)
a = ap.parse_args()
meta = json.load(open(a.ckpt.replace(".pt", ".json")))
targs = meta["args"]
seen = meta["families_seen"]
P = meta["baseline_params"]


def map_family(fam, cfg):
    if fam in seen:
        return fam
    f = (fam or "").lower()
    d = cfg.get("data", {})
    if "marin" in f or (d.get("eval_dataset") == "c4_en" and "llama" in str(d.get("tokenizer", "")).lower()):
        cands = ["A-MARIN-NCC", "ncpl_marin"]
    elif "steplaw" in f and "gpu-steplaw" in seen:
        cands = ["gpu-steplaw"]
    elif d.get("eval_dataset") == "dclm_heldout":
        cands = ["gpu-sobol", "gpu-steplaw", "B-OPT-gpu"]
    else:
        cands = []
    for c in cands:
        if c in seen:
            return c
    return None


reqs = [json.loads(l) for l in open(a.requests) if l.strip()]
runs, code, skipped = [], {}, []
for q in reqs:
    fam = map_family(q.get("family"), q["config"])
    if fam is None:
        skipped.append(q["request_id"]); continue
    files = {}
    for fn, t in (q.get("files") or {}).items():
        h = hashlib.sha1(t.encode()).hexdigest()[:16]; code[h] = t; files[fn] = h
    cfg = dict(q["config"]); cfg.setdefault("family", q.get("family"))
    r = {"run_id": q["request_id"], "family": fam, "config": cfg, "files": files,
         "losses": {int(s): 0.0 for s in q["eval_steps"]}, "ncpl": None}
    if targs["mode"] == "ncpl" or fam.startswith("ncpl"):
        # NCPL-family runs carry NCPL's (model size, data size) units in training (the baseline uses them), so they
        # are rebuilt here in every mode
        try:
            conv = to_ncpl(cfg, fam.split("_")[-1] if fam.startswith("ncpl") else None)
        except ValueError:
            conv = None
        if conv is None and targs["mode"] == "ncpl":
            skipped.append(q["request_id"]); continue
        if conv is not None:
            r["ncpl"] = {"conf": conv[0], "max_step": conv[1]}
    runs.append(r)
base = a.base or targs["base"]
tok = AutoTokenizer.from_pretrained(base)
rend = Renderer(tok, mode=targs["mode"], query=targs["query"], code=code, code_chars=targs["code_chars"])
model = ScalingLawForecaster(base, dtype=torch.float32, lora={"r": targs["lora"], "targets": targs["lora_targets"].split(",")} if targs.get("lora") else None)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True)
model.cuda()
if targs["baseline"] == "curve":
    cb = CurveBaseline(); cb.P = P; base_fn = cb.fn
else:
    base_fn = lambda r: (lambda s, c=chin(P[r["family"]], *nd_of(r)): c)
pk = {"causal": True, "qchunk": targs["k"]} if targs.get("attn") == "causal" else {}
preds = predict(model, rend, runs, None, residual_fn=base_fn, **pk)
json.dump({"runs": [{"run_id": k, "predictions": {str(s): v for s, v in sorted(d.items())}} for k, d in preds.items()],
           "skipped_not_expressible": skipped}, open(a.out, "w"))
print(f"{len(preds)} predicted, {len(skipped)} skipped")
