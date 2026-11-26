#!/usr/bin/env python3
"""Tables for the LLM-track pilot: per-target errors, cost per prediction, audit results.

    python scripts/llmtrack_report.py --scores <dir>/scores.json --sessions <session_root> \
        --session T0-val=T0-opus-b0,T0-opus-b1 ... --clean-exclude <run_id,...> -o <dir>/report.md
"""
import argparse
import json
from pathlib import Path


def short(rid: str) -> str:
    if rid.startswith("ncpl_marin_sweep-"):
        return "marin " + rid[len("ncpl_marin_sweep-"):][:34]
    if rid.startswith("ncpl_steplaw_"):
        return "steplaw " + rid.split("numl")[1][3:].replace("_mlr1e-5", "").replace("_mlr1.00e-05", "").replace("_mlr1.00E-05", "")
    return rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--session", action="append", default=[], help="predictor_name=session1,session2")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    sc = json.loads(Path(a.scores).read_text())
    preds = {k: v for k, v in sc["predictors"].items() if v.get("valid")}
    names = list(preds)
    per = {n: {c["config_id"]: c for c in preds[n]["per_config"]} for n in names}
    ids = sorted(sc["targets"], key=lambda r: (r.split("_")[0] + r.split("_")[1], r))
    L = ["## Per target: curve MAE over the last 90% (final abs error), nats", "",
         "| target | true final | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for rid in ids:
        yF = per[names[0]][rid]["yF"]
        L.append(f"| {short(rid)} | {yF:.4f} | " + " | ".join(
            f"{per[n][rid]['e']:.4f} ({per[n][rid]['eF']:.4f})" for n in names) + " |")
    L += ["", "## Cost per prediction (session totals / K=10)", "",
          "| predictor | session | audit | valid | tokens total (input incl. cache / output) per pred | "
          "list USD per pred | wall s per pred | sandbox calls | sandbox CPU-s | denied attempts |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    root = Path(a.sessions)
    for spec in a.session:
        name, ss = spec.split("=", 1)
        for s in ss.split(","):
            au = json.loads((root / s / "audit.json").read_text())
            fi = json.loads((root / s / "finalize.json").read_text())
            pp = au["per_prediction"]
            L.append(f"| {name} | {s} | {au['verdict']} | {fi['valid']} | {pp['tokens_total']:,.0f} "
                     f"({pp['input_tokens_incl_cache']:,.0f} / {pp['output_tokens']:,.0f}) | "
                     f"{pp['cost_usd_list']:.3f} | {au['wall_s'] / au['n_targets']:.0f} | {au['lcbox_calls']} | "
                     f"{au['lcbox_cpu_s']:.0f} | {len(au['denied_attempts'])} |")
    Path(a.output).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
