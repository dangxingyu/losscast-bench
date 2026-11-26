#!/usr/bin/env python3
"""Machine-readable summary of the LLM-track pilot (read by the project page) + paired tables.

    python scripts/llmtrack_summary.py --final <results>/final --sessions <session_root>

Writes <final>/summary.json and <final>/paired_ncpl15.md. Per predictor: ncpl15 (and all20 where valid)
macro + per-source Curve MAE / Final MAE with 95% CIs; for LLM rows, cost per prediction (input tokens incl.
cache reads, output tokens, list USD, wall minutes, T1 sandbox CPU-seconds) aggregated over the two sessions.
"""
import argparse
import json
from pathlib import Path

LLM = {  # predictor -> (sessions, tier, public data, note)
    "T0-trainonly": (["T0tr-opus-b0", "T0tr-opus-b1"], "T0", "train", ""),
    "T1-trainonly": (["T1tr-opus-b0", "T1tr-opus-b1"], "T1", "train",
                     "local sandbox, pilot caps 120 CPU-s/call, 600 CPU-s/session"),
    "T0-valpublic": (["T0-opus-b0", "T0-opus-b1"], "T0", "train+val",
                     "lookup in dense val sweeps, not skill; pre-arch-fix Marin configs; sibling rule v1"),
    "T1-valpublic": (["T1v2-opus-b0", "T1v2-opus-b1"], "T1", "train+val",
                     "lookup in dense val sweeps, not skill; local sandbox, pilot caps"),
    "T1-valpublic-sbxbroken": (["T1-opus-b0", "T1-opus-b1"], "T1 (sandbox failed after 3 calls)", "train+val",
                               "Iris sandbox could not install packages; effectively T0; sibling rule v1"),
}
KIND = {"nearest-valpublic": "reference", "nearest-trainonly": "reference", "chinchilla-hoffmann": "reference",
        "xgboost_ultimate_v0settings": "baseline (v0 val-selected settings; footnote only)",
        "ncpl_intermediate": "NCPL released checkpoint (OptimizerStudy/NCPL-intermediate), run by harness"}
FAM = ("ncpl_marin", "ncpl_steplaw", "nanochat")


def view(r):
    if not r.get("valid"):
        return None
    out = {"macro": {k: [r["macro"]["metrics"][k]] + r["macro"]["ci95"][k] for k in ("cmae", "fmae")}}
    for f, fr in r["families"].items():
        out[f] = {k: [fr["metrics"][k]] + fr["ci95"][k] for k in ("cmae", "fmae")}
        out[f]["frho"] = fr["metrics"]["frho"]
        out[f]["n_configs"] = fr["n_configs"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--sessions", required=True)
    a = ap.parse_args()
    fd, sd = Path(a.final), Path(a.sessions)
    sc = {v: json.loads((fd / v / "scores.json").read_text()) for v in ("ncpl15", "all20", "clean17")}
    preds = {}
    for name in sc["ncpl15"]["predictors"]:
        e = {"kind": "llm" if name in LLM else KIND.get(name, "baseline (train-only selection, harness)")}
        for v in ("ncpl15", "all20", "clean17"):
            r = sc[v]["predictors"].get(name)
            e[v] = view(r) if r else None
        if name in LLM:
            ss, tier, public, note = LLM[name]
            e.update(tier=tier, public_data=public, note=note, model="claude-opus-5-5", effort="high",
                     sessions=ss, k_per_session=10)
            n = tin = tout = usd = wall = cpu = 0
            aud = []
            for s in ss:
                au = json.loads((sd / s / "audit.json").read_text())
                fi = json.loads((sd / s / "finalize.json").read_text())
                t = au["tokens"]
                n += au["n_targets"]
                tin += t["input"] + t["cache_write"] + t["cache_read"]
                tout += t["output"]
                usd += au["cost_usd_list"]
                wall += au["wall_s"]
                cpu += au["lcbox_cpu_s"]
                aud.append({"session": s, "audit": au["verdict"], "valid": fi["valid"],
                            "denied_attempts": len(au["denied_attempts"]), "sandbox_calls": au["lcbox_calls"],
                            "killed_by_cap": au.get("killed_by_cap")})
            e["cost_per_prediction"] = {"input_tokens_incl_cache": tin / n, "output_tokens": tout / n,
                                        "usd_list": usd / n, "wall_minutes": wall / n / 60,
                                        "t1_cpu_seconds": cpu / n}
            e["session_audits"] = aud
        preds[name] = e

    wanted = [("T0-trainonly", "ncpl_intermediate"), ("T1-trainonly", "ncpl_intermediate"),
              ("T1-trainonly", "xgboost_ultimate"), ("T1-trainonly", "T0-trainonly"),
              ("T0-trainonly", "xgboost_ultimate"), ("ncpl_intermediate", "xgboost_ultimate")]
    pr = sc["ncpl15"]["paired"]
    rows, L = [], ["Paired differences on the 15 NCPL-family val targets (A - B; Curve MAE / Final MAE, negative = A "
                   "better; 95% paired stratified bootstrap CI, 2,000 resamples). Val is public; 8 Marin + 7 StepLaw runs.",
                   "", "| A - B | scope | Curve MAE diff [95% CI] | verdict | Final MAE diff [95% CI] | verdict |",
                   "|---|---|---|---|---|---|"]
    for A, B in wanted:
        key = f"{A} - {B}"
        if key in pr:
            v, sign = pr[key], 1
        elif f"{B} - {A}" in pr:  # flip
            v, sign = pr[f"{B} - {A}"], -1
        else:
            continue
        flip = {"A better": "B better", "B better": "A better", "not distinguishable": "not distinguishable"}
        for scope, d in [("macro", v["macro"])] + [(f, v["families"][f]) for f in ("ncpl_marin", "ncpl_steplaw")]:
            c, fm = d["cmae"], d["fmae"]
            cd = [sign * c["diff"]] + sorted(sign * x for x in c["ci95"])
            fdd = [sign * fm["diff"]] + sorted(sign * x for x in fm["ci95"])
            cv = c["verdict"] if sign == 1 else flip[c["verdict"]]
            fv = fm["verdict"] if sign == 1 else flip[fm["verdict"]]
            rows.append({"A": A, "B": B, "scope": scope, "cmae_diff": cd, "cmae_verdict": cv,
                         "fmae_diff": fdd, "fmae_verdict": fv})
            L.append(f"| {key} | {scope} | {cd[0]:+.4f} [{cd[1]:+.4f}, {cd[2]:+.4f}] | {cv} | "
                     f"{fdd[0]:+.4f} [{fdd[1]:+.4f}, {fdd[2]:+.4f}] | {fv} |")
    summary = {
        "title": "LossCast-Bench LLM-predictor track pilot (val, 2026-11-26)",
        "split": "val (public; the model may have seen these runs in pretraining)",
        "targets": "pilot_targets.json (20 runs: 8 ncpl_marin, 7 ncpl_steplaw, 5 nanochat)",
        "metric": "Curve MAE over the last 90% of training (nats), Final MAE; each run weighs 1; macro over sources; "
                  "95% stratified bootstrap CIs (2,000). Values are [point, lo, hi].",
        "views": {"ncpl15": "15 Marin + StepLaw targets (NCPL-intermediate covers these only)",
                  "all20": "all 20 targets", "clean17": "20 minus 3 targets with seed/re-run siblings in "
                  "the val-public pools of sibling rule v1"},
        "claim_boundary": "Pilot on public val, one seed, 2 sessions per cell; val-public rows measure lookup in "
                          "dense sweeps, not skill; no test claims.",
        "predictors": preds, "paired_ncpl15": rows,
    }
    (fd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (fd / "paired_ncpl15.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
