#!/usr/bin/env python3
"""Score a predictions file with the v1 metrics (EVAL_SPEC section 3), fail-closed.

    python scripts/score_v1.py -p preds.json --split val [--families ncpl_marin,ncpl_steplaw] [-o result.json]
    python scripts/score_v1.py -p preds.json --manifest private/test_v1/manifest.json -o result.json
    python scripts/score_v1.py -p A.json --compare B.json --split val     # paired bootstrap A - B

On public splits each run is its own config (one seed, no floor) and the family is the source.
``--families`` restricts the requested set (e.g. a predictor that cannot express nanochat configs); the submission
must then cover exactly those runs. Exit code 2 if the submission is rejected.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from losscast_bench.evaluation import (  # noqa: E402
    SubmissionError, collapse_run_predictions, paired_compare, parse_prediction_file, public_result, score,
    targets_from_manifest, targets_from_split,
)

FMT = [("cmae", "Curve MAE", 4), ("fmae", "Final MAE", 4), ("frmse", "Final RMSE", 4), ("frho", "Final rho", 4),
       ("huber", "Huber", 6), ("cmae_all", "Curve MAE (all)", 4), ("pooled_huber", "pooled Huber (v0)", 6)]


def table(res: dict) -> str:
    rows = ["| family | n | " + " | ".join(n for _, n, _ in FMT) + " |", "|---|---|" + "---|" * len(FMT)]

    def cell(m, ci, k, d):
        v = m.get(k)
        if v is None:
            return "n/a"
        c = ci.get(k)
        return f"{v:.{d}f} [{c[0]:.{d}f}, {c[1]:.{d}f}]" if c else f"{v:.{d}f}"

    for f, r in res["families"].items():
        rows.append(f"| {f} | {r['n_configs']} | " + " | ".join(cell(r["metrics"], r["ci95"], k, d) for k, _, d in FMT) + " |")
    m = res["macro"]
    rows.append("| **macro** | " + str(res["n_configs"]) + " | " + " | ".join(cell(m["metrics"], m["ci95"], k, d) for k, _, d in FMT) + " |")
    if any("floor_cmae" in r["metrics"] for r in res["families"].values()):
        rows.append("")
        rows.append("| family | floor Curve MAE | floor Final MAE | seed-vs-seed rho | excess Curve MAE |")
        rows.append("|---|---|---|---|---|")
        for f, r in res["families"].items():
            mm = r["metrics"]
            if "floor_cmae" in mm:
                rows.append(f"| {f} | {mm['floor_cmae']:.4f} | {mm['floor_fmae']:.4f} | {mm['floor_frho']:.4f} | {mm['excess_cmae']:.4f} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--predictions", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--families", default=None, help="comma-separated subset of families to request")
    ap.add_argument("--compare", default=None, help="second predictions file for a paired comparison")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--public", action="store_true", help="drop per-config rows from the output")
    ap.add_argument("--pair-seeds", action="store_true",
                    help="public split: group runs by (family, config_id) into multi-seed configs (floors)")
    a = ap.parse_args()

    groups = None
    if a.manifest:
        targets, man = targets_from_manifest(Path(a.manifest))
        groups = {c["config_id"]: c.get("part", "A") for c in man["configs"]}  # Part A / Part B macros
    elif a.split:
        targets = targets_from_split(a.split, a.data_dir, pair_seeds=a.pair_seeds)
    else:
        ap.error("--split or --manifest required")
    if a.families:
        keep = set(a.families.split(","))
        targets = {k: t for k, t in targets.items() if t.family in keep}
        if not targets:
            ap.error(f"no configs in families {keep}")
    preds, perr = parse_prediction_file(a.predictions)
    if a.pair_seeds:
        preds = collapse_run_predictions(preds, targets)
    preds = {k: v for k, v in preds.items() if k in targets or not a.families}
    try:
        if a.compare:
            pb, perr_b = parse_prediction_file(a.compare)
            if perr or perr_b:
                raise SubmissionError(perr + perr_b)
            pb = {k: v for k, v in pb.items() if k in targets or not a.families}
            res = paired_compare(preds, pb, targets, n_boot=a.n_boot, seed=a.seed)
            print(json.dumps(res, indent=2))
        else:
            res = score(preds, targets, n_boot=a.n_boot, seed=a.seed, parse_errors=perr,
                        groups={k: v for k, v in groups.items() if k in targets} if groups else None)
            print(table(res))
    except SubmissionError as e:
        print(f"REJECTED ({len(e.errors)} errors):", file=sys.stderr)
        for x in e.errors[:30]:
            print("  -", x, file=sys.stderr)
        sys.exit(2)
    if a.output:
        out = public_result(res) if a.public else res
        out["_meta"] = {"predictions": str(a.predictions), "split": a.split, "manifest": a.manifest,
                        "families": a.families, "n_boot": a.n_boot, "seed": a.seed}
        Path(a.output).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
