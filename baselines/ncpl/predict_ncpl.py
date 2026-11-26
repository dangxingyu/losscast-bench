#!/usr/bin/env python3
"""NCPL (released checkpoint) as a v1 predictor: requests.jsonl -> predictions.json (EVAL_SPEC 4.2).

Needs a GPU, the authors' code (github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law, pinned commit
4f6e64b0144ec0fa8070a4398e3aebe33a8b11b1) and the checkpoint (HF OptimizerStudy/NCPL-intermediate) plus its base
model (Qwen/Qwen3-1.7B revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e; NCPL-intermediate revision
e1a7faeb82fd42daf38858a775021e23dbd9607b). Because it needs a GPU it runs outside the CPU sandbox, as a trusted baseline: the server
writes requests (restricted with --families to what NCPL can express: marin, steplaw), this script answers them,
and scoring is the same fail-closed path as for any submission (scripts/score_v1.py or the server).

    python baselines/ncpl/predict_ncpl.py --requests requests.jsonl --out predictions.json \
        --ckpt /root/cache/models/NCPL-intermediate --base /root/cache/models/Qwen3-1.7B --ncpl-code /root/cache/ncpl

Each request is converted with losscast_bench.evaluation.ncpl_convert.to_ncpl (checked against NCPL's own inputs on
all 5,086 public runs) and queried with the authors' tokenization: prefix + "max step: N" + "frac: f" + "loss: ",
one query per requested step (prediction = Chinchilla residual head + NCPL's per-source Chinchilla term).
Requests NCPL cannot express are skipped and reported (the submission then fails closed unless the request set was
restricted to NCPL's families).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from losscast_bench.evaluation.ncpl_convert import family_from_request, to_ncpl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--requests", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--ncpl-code", required=True)
ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()

sys.path.insert(0, os.path.join(a.ncpl_code, "src"))
from transformers import AutoTokenizer  # noqa: E402
import generate_dataset as G  # noqa: E402
from model import ScalingLawForecaster  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
tok = AutoTokenizer.from_pretrained(a.base, use_fast=True)
model = ScalingLawForecaster(base_model_name=a.base, init_from_pretrained=True, force_fp32=True)
ck = torch.load(os.path.join(a.ckpt, "pytorch_model.bin"), map_location="cpu", weights_only=False)
sd = ck.get("model_state_dict", ck)
model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}, strict=True)
model.to(dev).eval()
targs = SimpleNamespace(context=True, number_token_input=True, rescale=True, intermediate=False)
FL = tok("final loss: ", add_special_tokens=False).input_ids
FR = tok("frac: ", add_special_tokens=False).input_ids
LO = tok("loss: ", add_special_tokens=False).input_ids

reqs = [json.loads(ln) for ln in open(a.requests) if ln.strip()]
queries, skipped = [], []
for r in reqs:
    conv = to_ncpl(r["config"], family_from_request(r.get("family")))
    if conv is None:
        skipped.append(r["request_id"])
        continue
    conf, max_step = conv
    ex = {"source": conf["source"], "name": r["request_id"], "conf": conf, "max_step": max_step,
          "final_loss": 0.0, "c4en_steps": [], "c4en_losses": [], "smoothed_loss_steps": [], "smoothed_loss": []}
    tex = G.tokenize_example(ex, tok, targs)[-1]
    ids, msk, val = tex["input_ids"][:-1], tex["is_number_mask"][:-1], tex["number_values_filled"][:-1]
    assert list(ids[-len(FL):]) == FL
    ids, msk, val = list(ids[:-len(FL)]), list(msk[:-len(FL)]), list(val[:-len(FL)])
    for s in r["eval_steps"]:
        queries.append((r["request_id"], s, (ids + FR + [0] + LO, msk + [0] * len(FR) + [1] + [0] * len(LO),
                                             val + [0.0] * len(FR) + [s / max_step] + [0.0] * len(LO)),
                        tex["chinchilla"]))
print(f"{len(reqs)} requests, {len(skipped)} not expressible by NCPL, {len(queries)} queries", flush=True)


def run_batch(seqs):
    L, B = max(len(s[0]) for s in seqs), len(seqs)
    ids = torch.zeros(B, L, dtype=torch.long); msk = torch.zeros(B, L, dtype=torch.bool)
    val = torch.zeros(B, L); att = torch.zeros(B, L, dtype=torch.long)
    for i, (x, m, v) in enumerate(seqs):
        n = len(x)
        ids[i, :n] = torch.tensor(x); msk[i, :n] = torch.tensor(m, dtype=torch.bool)
        val[i, :n] = torch.tensor(v); att[i, :n] = 1
    with torch.no_grad():
        out = model(ids.to(dev), msk.to(dev), val.to(dev), att.to(dev))
    last = torch.tensor([len(s[0]) - 1 for s in seqs])
    return out[torch.arange(B), last].float().cpu().tolist()


t0 = time.time()
preds = {}
for i in range(0, len(queries), a.bs):
    chunk = queries[i:i + a.bs]
    for (rid, s, _, chin), p in zip(chunk, run_batch([c[2] for c in chunk])):
        preds.setdefault(rid, {})[str(s)] = p + chin
with open(a.out, "w") as f:
    json.dump({"runs": [{"run_id": k, "predictions": v} for k, v in preds.items()],
               "skipped_not_expressible": skipped}, f)
print(f"wrote {len(preds)} predictions in {time.time()-t0:.0f}s", flush=True)
