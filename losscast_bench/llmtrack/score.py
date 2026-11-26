"""Score LLM-track sessions and reference predictors on the same fixed val targets (EVAL_SPEC 3).

    python -m losscast_bench.llmtrack.score --targets pilot_targets.json \
        --pred T0=sessions/T0-opus-b0/predictions_runid.json,sessions/T0-opus-b1/predictions_runid.json \
        --pred nearest=nearest.json --pred chinchilla=chinchilla.json \
        --ref nearest --ref chinchilla -o results/llmtrack/

A predictor may be given as several comma-separated files (one per session batch); they are merged
and must together cover every target exactly once. Scoring uses losscast_bench.evaluation.v1
(fail-closed validation, per-run curve MAE over the last 90%, final error, per-source aggregation
with every run weighing 1, macro over sources, stratified bootstrap CIs, paired bootstrap).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evaluation.targets import targets_from_split
from ..evaluation.v1 import SubmissionError, paired_compare, parse_prediction_file, score

REPO = Path(__file__).resolve().parents[2]


def load_merged(paths: str) -> tuple[dict, list[str]]:
    preds, errs = {}, []
    for p in paths.split(","):
        d, e = parse_prediction_file(p)
        errs += e
        for k, v in d.items():
            if k in preds:
                errs.append(f"{k} predicted in more than one file")
            preds[k] = v
    return preds, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--pred", action="append", default=[], help="name=path[,path...]")
    ap.add_argument("--ref", action="append", default=[], help="reference predictor names for paired diffs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--families", default=None, help="score only these sources (comma-separated)")
    ap.add_argument("--exclude", default=None, help="comma-separated run ids to leave out (e.g. leak-flagged)")
    ap.add_argument("-o", "--outdir", required=True)
    a = ap.parse_args()

    ids = json.loads(Path(a.targets).read_text())["run_ids"]
    targets = targets_from_split(a.split, Path(a.data_dir), only=set(ids))
    assert set(targets) == set(ids), "targets missing from split"
    if a.families:
        fams = set(a.families.split(","))
        targets = {k: v for k, v in targets.items() if v.family in fams}
    if a.exclude:
        for k in a.exclude.split(","):
            targets.pop(k, None)
    ids = sorted(targets)

    res, preds_ok = {}, {}
    for spec in a.pred:
        name, paths = spec.split("=", 1)
        preds, errs = load_merged(paths)
        preds = {k: v for k, v in preds.items() if k in targets}  # subset views drop the other targets
        try:
            r = score(preds, targets, n_boot=a.n_boot, seed=0, parse_errors=errs)
            res[name] = {"valid": True, "files": paths.split(","), **r}
            preds_ok[name] = preds
        except SubmissionError as e:
            res[name] = {"valid": False, "files": paths.split(","), "errors": e.errors[:20]}
    paired = {}
    for ref in a.ref:
        if ref not in preds_ok:
            continue
        for name, p in preds_ok.items():
            if name != ref:
                paired[f"{name} - {ref}"] = paired_compare(p, preds_ok[ref], targets, n_boot=a.n_boot, seed=0)

    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "scores.json").write_text(json.dumps({"targets": ids, "predictors": res, "paired": paired}, indent=2) + "\n")
    md = render(res, paired)
    (od / "scores.md").write_text(md)
    print(md)


def _f(x, nd=4):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def render(res: dict, paired: dict) -> str:
    fams = sorted({f for r in res.values() if r.get("valid") for f in r["families"]})
    L = [f"Val (public; the model may have seen these runs in pretraining). {sum(next(r['families'][f]['n_configs'] for r in res.values() if r.get('valid')) for f in fams)} targets: "
         + ", ".join(f"{f} {next(r['families'][f]['n_configs'] for r in res.values() if r.get('valid'))}" for f in fams)
         + ". Curve MAE = mean |error| over the last 90% of each curve (nats); each run weighs 1; macro = mean"
         " over sources; 95% CIs by stratified bootstrap over runs (2,000 resamples). No seed floor on val.", "",
         "| predictor | macro Curve MAE [95% CI] | macro Final MAE | " + " | ".join(
             f"{f} CMAE / FMAE / rho" for f in fams) + " | Curve MAE all ckpts |",
         "|---|---|---|" + "---|" * len(fams) + "---|"]
    for name, r in res.items():
        if not r.get("valid"):
            L.append(f"| {name} | INVALID: {r['errors'][0][:80]} |" + " |" * (len(fams) + 2))
            continue
        m, ci = r["macro"]["metrics"], r["macro"]["ci95"]
        cells = [name, f"{_f(m['cmae'])} [{_f(ci['cmae'][0])}, {_f(ci['cmae'][1])}]", _f(m["fmae"])]
        for f in fams:
            fm = r["families"][f]["metrics"]
            cells.append(f"{_f(fm['cmae'])} / {_f(fm['fmae'])} / {_f(fm['frho'], 2)}")
        cells.append(_f(m["cmae_all"]))
        L.append("| " + " | ".join(cells) + " |")
    if paired:
        L += ["", "Paired differences (A - B; negative = A better for CMAE/FMAE), macro over sources:", "",
              "| A - B | Curve MAE diff [95% CI] | verdict | Final MAE diff [95% CI] | verdict |", "|---|---|---|---|---|"]
        for k, v in paired.items():
            c, fm = v["macro"]["cmae"], v["macro"]["fmae"]
            L.append(f"| {k} | {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['verdict']} | "
                     f"{fm['diff']:+.4f} [{fm['ci95'][0]:+.4f}, {fm['ci95'][1]:+.4f}] | {fm['verdict']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
