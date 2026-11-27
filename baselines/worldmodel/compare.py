#!/usr/bin/env python3
"""Score prediction files on val (or dev) and run paired bootstraps (EVAL_SPEC s3), A - B, 2,000 resamples.

    python compare.py --split val --pred A=path.json.gz --pred B=path.json.gz [--families ncpl_marin,ncpl_steplaw]
        [--pairs A:B,A:C] --out result.json
Reference files shipped in data/ref: NCPL-intermediate (harness, fp32), xgboost_ultimate(_kfold) (train-only).
Each pair is compared on the runs both files cover, restricted to --families.
"""
import argparse, gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lcb.v1 import paired_compare, score
from wm.data import load_runs
from wm.evalutil import targets_of

REF = Path(__file__).resolve().parent / "data" / "ref"
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val")
ap.add_argument("--pred", action="append", default=[])
ap.add_argument("--pairs", default="")
ap.add_argument("--families", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--n-boot", type=int, default=2000)
a = ap.parse_args()


def load(p):
    p = str(p)
    o = json.load(gzip.open(p) if p.endswith(".gz") else open(p))
    return {x["run_id"]: {int(k): float(v) for k, v in x["predictions"].items()} for x in o["runs"]}


preds = {"ncpl_int": load(REF / "ncpl_intermediate_curve.json.gz"),
         "xgb_ult_kfold": load(REF / "xgboost_ultimate_kfold.json.gz"),
         "xgb_ult": load(REF / "xgboost_ultimate.json.gz")}
for s in a.pred:
    k, v = s.split("=", 1)
    preds[k] = load(v)
runs, _ = load_runs()
if a.split == "dev":
    runs = [r for r in runs if r["split"] == "train" and r["dev"]]
else:
    runs = [r for r in runs if r["split"] == a.split]
fams = set(a.families.split(",")) if a.families else None
out = {"scores": {}, "pairs": {}}
for k, P in preds.items():
    rs = [r for r in runs if r["run_id"] in P and (fams is None or r["family"] in fams)]
    if not rs:
        continue
    res = score({r["run_id"]: P[r["run_id"]] for r in rs}, targets_of(rs), n_boot=a.n_boot)
    out["scores"][k] = {f: {"n": v["n_configs"], **{m: v["metrics"][m] for m in ("cmae", "fmae", "frho")},
                            "cmae_ci": v["ci95"]["cmae"]} for f, v in res["families"].items()}
    print(k, {f: round(v["cmae"], 4) for f, v in out["scores"][k].items()}, flush=True)
for pr in [x for x in a.pairs.split(",") if x]:
    A, B = pr.split(":")
    rs = [r for r in runs if r["run_id"] in preds[A] and r["run_id"] in preds[B] and (fams is None or r["family"] in fams)]
    t = targets_of(rs)
    c = paired_compare({r["run_id"]: preds[A][r["run_id"]] for r in rs}, {r["run_id"]: preds[B][r["run_id"]] for r in rs},
                       t, n_boot=a.n_boot, metrics=("cmae", "fmae"))
    out["pairs"][pr] = c
    print(pr, {f: (round(v["cmae"]["diff"], 4), [round(x, 4) for x in v["cmae"]["ci95"]], v["cmae"]["verdict"])
               for f, v in c["families"].items()}, "macro", round(c["macro"]["cmae"]["diff"], 4), c["macro"]["cmae"]["verdict"], flush=True)
json.dump(out, open(a.out, "w"), indent=1)
