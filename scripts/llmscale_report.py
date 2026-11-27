#!/usr/bin/env python3
"""Score LLM-track cells and baselines on a fixed val sample, by source, size and stratum, with paired
bootstrap intervals and a replicate-pair noise floor next to every number (EVAL_SPEC 3, val variant).

    python scripts/llmscale_report.py --data-dir DATA --targets targets.json \
        --pred T0-opus=s1/predictions_runid.json,s2/... --pred ncpl=ncpl.json.gz ... \
        --pair T0-opus:ncpl --pair T0-opus:xgboost_ultimate ... -o OUT

Predictors may cover only part of the targets (an LLM cell whose session failed): every table states n,
and each paired comparison uses the targets both predictors cover. A predictor file is validated
fail-closed per run (all steps of the run, finite, positive): a run with a bad prediction counts as
not covered and is listed.

Noise floor: val has no designed seed pairs. Replicate pairs = two runs (train or val) of the same
source whose configs are identical up to run_id/seed and run length within 1% (bundle.is_sibling), and
whose step grids overlap on >= 90% of the shorter grid. Per pair, over the common steps
t >= 0.1 * total_steps: curve floor mean |y1 - y2| / 2, final floor |y1 - y2| / 2 at the last common step
(EVAL_SPEC 3 formulas). Floors are reported per (source, size) where pairs exist; the seed pairs of the
v1 fleet runs (lcv1_*) are reported as a labelled proxy.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from losscast_bench.evaluation.v1 import Target, parse_prediction_file, score_config, spearman  # noqa: E402
from losscast_bench.llmtrack.bundle import is_sibling, sibling_key  # noqa: E402
from losscast_bench.llmtrack.sample import source_of  # noqa: E402
from losscast_bench.llmtrack.sample_scale import stratum  # noqa: E402

NB = 2000
SRC_NAME = {"marin": "ncpl_marin", "steplaw": "ncpl_steplaw", "nanochat": "nanochat"}


def load_losses(p: Path) -> dict[int, float]:
    return {int(k): float(v) for k, v in json.loads(p.read_text()).items()}


def size_of(cfg: dict) -> str:
    m = cfg["model"]
    return f"{m['n_layers']}x{m['d_model']}"


def size_label(src: str, size: str) -> str:
    return {"32x1024": "520m", "32x1536": "1.2b", "13x1280": "13x1280 (~0.45B)", "16x2048": "16x2048 (~1B)",
            "18x1152": "d18", "24x1536": "d24"}.get(size, size)


def load_pred(paths: str) -> tuple[dict, list[str]]:
    out, errs = {}, []
    for p in paths.split(","):
        if p.endswith(".gz"):
            with gzip.open(p, "rt") as f:
                d, e = parse_prediction_file(json.load(f))
        else:
            d, e = parse_prediction_file(p)
        errs += e
        for k, v in d.items():
            if k in out:
                errs.append(f"{k} in more than one file")
            out[k] = v
    return out, errs


def check_run(curve: dict | None, t: Target) -> str | None:
    if curve is None:
        return "missing"
    miss = set(t.steps) - set(curve)
    if miss:
        return f"missing {len(miss)} steps"
    for s in t.steps:
        v = curve[s]
        if not math.isfinite(v) or v <= 0 or v > 100:
            return f"bad value at step {s}"
    return None


# ── floors ──────────────────────────────────────────────────────────────────

def replicate_pairs(data_dir: Path) -> list[dict]:
    groups = defaultdict(list)
    for split in ("train", "val"):
        for d in sorted((data_dir / split).iterdir()):
            if not (d / "config.json").exists() or not (d / "losses.json").exists():
                continue
            cfg = json.loads((d / "config.json").read_text())
            src = "lcv1:" + cfg.get("family", d.name.split("_")[1]) if d.name.startswith("lcv1") else source_of(d.name)
            groups[(src, sibling_key(cfg))].append((split, d, cfg))
    pairs = []
    for (src, _), runs in groups.items():
        if len(runs) < 2:
            continue
        used = set()
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                if i in used or j in used:
                    continue
                (s1, d1, c1), (s2, d2, c2) = runs[i], runs[j]
                if not is_sibling(c1, c2):
                    continue
                y1, y2 = load_losses(d1 / "losses.json"), load_losses(d2 / "losses.json")
                common = sorted(set(y1) & set(y2))
                if len(common) < 0.9 * min(len(y1), len(y2)) or len(common) < 3:
                    continue
                T = min(c1["schedule"].get("total_steps") or max(y1), c2["schedule"].get("total_steps") or max(y2))
                tail = [s for s in common if s >= 0.1 * T] or [common[-1]]
                n = float(np.mean([abs(y1[s] - y2[s]) / 2 for s in tail]))
                nF = abs(y1[common[-1]] - y2[common[-1]]) / 2
                identical = all(y1[s] == y2[s] for s in common)
                used |= {i, j}
                # rerun: same run name up to the trailing hash / seed suffix (a re-run or a seed pair);
                # variant: same config.json but a different run name (Marin names hash hyperparameters that
                # config.json does not record, e.g. bf16 vs f32 weights), so the pair measures input ambiguity
                kind = "rerun" if _prefix(d1.name) == _prefix(d2.name) else "variant"
                pairs.append({"source": src, "size": size_of(c1), "splits": s1 + "+" + s2, "a": d1.name,
                              "b": d2.name, "n": n, "nF": nF, "identical_curves": identical, "kind": kind,
                              "unstable": 2 * nF > 0.1})
    return pairs


def _prefix(run_id: str) -> str:
    import re
    return re.sub(r"(-[0-9a-f]{6}|_seed\d+|[-_]s\d+)$", "", run_id)


# seed floor per scored source: own re-run pairs + the v1 fleet's seed pairs of the matching pipeline (proxy)
SEED_SOURCES = {"marin": ["marin", "lcv1:A-MARIN-NCC"], "steplaw": ["steplaw", "lcv1:gpu-steplaw"],
                "nanochat": ["nanochat"]}


def _agg(ps: list[dict], note: str) -> dict:
    return {"n_pairs": len(ps), "floor_cmae": float(np.mean([p["n"] for p in ps])),
            "floor_fmae": float(np.mean([p["nF"] for p in ps])), "floor_cmae_median": float(np.median([p["n"] for p in ps])),
            "pairs_by_source": dict(sorted({p["source"]: sum(q["source"] == p["source"] for q in ps) for p in ps}.items())),
            "note": note}


def floor_table(pairs: list[dict]) -> dict:
    good = [p for p in pairs if not p["identical_curves"] and not p["unstable"]]
    out = {"seed": {}, "ambiguity": {},
           "dropped": {"identical_curves": sum(p["identical_curves"] for p in pairs),
                       "unstable_final_gap_gt_0.1": sum(p["unstable"] and not p["identical_curves"] for p in pairs)}}
    for src, srcs in SEED_SOURCES.items():
        ps = [p for p in good if p["kind"] == "rerun" and p["source"] in srcs]
        if ps:
            own = sum(p["source"] == src for p in ps)
            out["seed"][src] = _agg(ps, f"{own} own re-run pairs + {len(ps) - own} v1-fleet seed pairs (proxy pipeline)")
    for key_fn in (lambda p: p["source"], lambda p: f"{p['source']}|{p['size']}"):
        g = defaultdict(list)
        for p in good:
            if p["kind"] == "variant" and not p["source"].startswith("lcv1"):
                g[key_fn(p)].append(p)
        for k, ps in g.items():
            out["ambiguity"][k] = _agg(ps, "config-identical runs with different run names")
    return out


# ── scoring ─────────────────────────────────────────────────────────────────

def boot_mean(x: np.ndarray, rng, nb=NB) -> list[float]:
    if len(x) == 0:
        return [float("nan")] * 2
    idx = rng.integers(0, len(x), size=(nb, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_macro(vals_by_src: dict[str, np.ndarray], rng, nb=NB) -> list[float]:
    ms = []
    for x in vals_by_src.values():
        idx = rng.integers(0, len(x), size=(nb, len(x)))
        ms.append(x[idx].mean(axis=1))
    m = np.mean(ms, axis=0)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_cluster(diff: dict[str, float], src_of: dict[str, str], batch_of: dict[str, int], macro: bool, rng,
                 nb=NB) -> list[float]:
    """Bootstrap over sessions: resample whole batches (every batch is one LLM session, so its runs share one
    strategy and are not independent); per-source means over the resampled runs, macro over sources if asked."""
    batches = sorted({batch_of[r] for r in diff})
    by_b = {b: [r for r in diff if batch_of[r] == b] for b in batches}
    srcs = sorted({src_of[r] for r in diff})
    stats = []
    for _ in range(nb):
        pick = rng.choice(batches, size=len(batches), replace=True)
        rs = [r for b in pick for r in by_b[b]]
        if macro:
            ms = [np.mean([diff[r] for r in rs if src_of[r] == s_]) for s_ in srcs if any(src_of[r] == s_ for r in rs)]
            stats.append(np.mean(ms))
        else:
            stats.append(np.mean([diff[r] for r in rs]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def verdict(ci):
    return "A better" if ci[1] < 0 else ("B better" if ci[0] > 0 else "not distinguishable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--pred", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[], help="A:B (paired difference A - B)")
    ap.add_argument("--floors", default=None, help="precomputed floors.json (else computed from data-dir)")
    ap.add_argument("-o", "--outdir", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    T = json.loads(Path(a.targets).read_text())
    ids = T["run_ids"]
    batch_of = {r: i for i, b in enumerate(T.get("batches", [])) for r in b}
    meta, targets = {}, {}
    for rid in ids:
        d = data / "val" / rid
        cfg = json.loads((d / "config.json").read_text())
        y = load_losses(d / "losses.json")
        src = source_of(rid)
        targets[rid] = Target(config_id=rid, family=SRC_NAME[src], total_steps=int(cfg["schedule"].get("total_steps") or max(y)),
                              seeds=[y])
        meta[rid] = {"source": src, "size": size_of(cfg), "stratum": "|".join(stratum(src, cfg))}
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)

    if a.floors:
        floors = json.loads(Path(a.floors).read_text())
    else:
        pairs = replicate_pairs(data)
        floors = floor_table(pairs)
        (od / "floor_pairs.json").write_text(json.dumps(pairs, indent=1) + "\n")
        (od / "floors.json").write_text(json.dumps(floors, indent=2) + "\n")

    # per-run scores
    runs, problems = {}, {}
    for spec in a.pred:
        name, paths = spec.split("=", 1)
        preds, errs = load_pred(paths)
        runs[name], problems[name] = {}, {"parse_errors": errs[:10], "runs": {}}
        for rid in ids:
            why = check_run(preds.get(rid), targets[rid])
            if why:
                problems[name]["runs"][rid] = why
                continue
            t = targets[rid]
            cs = score_config({s: preds[rid][s] for s in t.steps}, t)
            tail = t.tail_steps
            d = np.array([preds[rid][s] - t.seeds[0][s] for s in tail])
            # level = mean signed error over the scored tail; shape = mean |error - level|
            runs[name][rid] = {"e": cs.e, "eF": cs.eF, "e_all": cs.e_all, "pF": cs.pF, "yF": cs.yF,
                               "bias": float(d.mean()), "shape": float(np.mean(np.abs(d - d.mean())))}

    # groups: all / source / source|size / source|stratum
    groups = {"all": ids}
    for rid in ids:
        m = meta[rid]
        groups.setdefault(m["source"], []).append(rid)
        groups.setdefault(f"{m['source']}|{m['size']}", []).append(rid)
        sk = f"{m['source']}|{m['stratum']}"
        groups.setdefault(sk, []).append(rid)
        if m["source"] == "nanochat":
            lk = f"nanochat|{m['size']}|{'long' if 'long' in m['stratum'] else 'short'}"
            if lk != sk:
                groups.setdefault(lk, []).append(rid)
    groups["ncpl"] = [r for r in ids if meta[r]["source"] in ("marin", "steplaw")]

    def floor_for(g):
        """Seed floor for a group: the group's source floor; macro over sources for 'all'/'ncpl'."""
        srcs = {"all": ["marin", "steplaw", "nanochat"], "ncpl": ["marin", "steplaw"]}.get(g, [g.split("|")[0]])
        fs = [floors["seed"].get(s) for s in srcs]
        if any(f is None for f in fs):
            return None
        amb = floors["ambiguity"].get("|".join(g.split("|")[:2])) or (floors["ambiguity"].get(g.split("|")[0])
                                                                      if len(srcs) == 1 else None)
        return {"floor_cmae": float(np.mean([f["floor_cmae"] for f in fs])),
                "floor_fmae": float(np.mean([f["floor_fmae"] for f in fs])), "n_pairs": sum(f["n_pairs"] for f in fs),
                "ambiguity_cmae": amb["floor_cmae"] if amb else None, "ambiguity_n": amb["n_pairs"] if amb else 0}

    rng = np.random.default_rng(0)
    table = {}
    for name, rr in runs.items():
        table[name] = {}
        for g, gids in groups.items():
            cov = [r for r in gids if r in rr]
            if not cov:
                continue
            e = np.array([rr[r]["e"] for r in cov])
            eF = np.array([rr[r]["eF"] for r in cov])
            row = {"n": len(cov), "n_group": len(gids), "cmae": float(e.mean()), "fmae": float(eF.mean()),
                   "abs_level": float(np.mean([abs(rr[r]["bias"]) for r in cov])),
                   "shape": float(np.mean([rr[r]["shape"] for r in cov])),
                   "mean_signed_level": float(np.mean([rr[r]["bias"] for r in cov]))}
            if g in ("all", "ncpl"):
                if {meta[r]["source"] for r in cov} != {meta[r]["source"] for r in gids}:
                    continue  # a macro over sources needs every source (NCPL cannot express nanochat)
                by = defaultdict(list)
                byF = defaultdict(list)
                for r in cov:
                    by[meta[r]["source"]].append(rr[r]["e"])
                    byF[meta[r]["source"]].append(rr[r]["eF"])
                row["cmae"] = float(np.mean([np.mean(v) for v in by.values()]))
                row["fmae"] = float(np.mean([np.mean(v) for v in byF.values()]))
                row["cmae_ci"] = boot_macro({k: np.array(v) for k, v in by.items()}, rng)
                row["fmae_ci"] = boot_macro({k: np.array(v) for k, v in byF.items()}, rng)
                row["aggregation"] = "macro over sources"
            else:
                row["cmae_ci"] = boot_mean(e, rng)
                row["fmae_ci"] = boot_mean(eF, rng)
                if len(cov) >= 5:
                    row["frho"] = float(spearman([rr[r]["pF"] for r in cov], [rr[r]["yF"] for r in cov]))
            row["floor"] = floor_for(g)
            table[name][g] = row

    paired = {}
    for spec in a.pair:
        A, B = spec.split(":")
        if A not in runs or B not in runs:
            continue
        paired[spec] = {}
        for g, gids in groups.items():
            cov = [r for r in gids if r in runs[A] and r in runs[B]]
            if len(cov) < 3:
                continue
            res = {"n": len(cov)}
            for mkey in ("e", "eF"):
                if g in ("all", "ncpl"):
                    if {meta[r]["source"] for r in cov} != {meta[r]["source"] for r in gids}:
                        break
                    by = defaultdict(list)
                    for r in cov:
                        by[meta[r]["source"]].append(runs[A][r][mkey] - runs[B][r][mkey])
                    d = float(np.mean([np.mean(v) for v in by.values()]))
                    ci = boot_macro({k: np.array(v) for k, v in by.items()}, rng)
                else:
                    x = np.array([runs[A][r][mkey] - runs[B][r][mkey] for r in cov])
                    d, ci = float(x.mean()), boot_mean(x, rng)
                res["cmae" if mkey == "e" else "fmae"] = {"diff": d, "ci95": ci, "verdict": verdict(ci)}
                if batch_of and all(r in batch_of for r in cov) and len({batch_of[r] for r in cov}) >= 5:
                    dd = {r: runs[A][r][mkey] - runs[B][r][mkey] for r in cov}
                    cc = boot_cluster(dd, {r: meta[r]["source"] for r in cov}, batch_of, g in ("all", "ncpl"), rng)
                    res["cmae" if mkey == "e" else "fmae"].update(ci95_session=cc, verdict_session=verdict(cc))
            if "cmae" not in res:
                continue
            win = np.mean([runs[A][r]["e"] < runs[B][r]["e"] for r in cov])
            res["frac_runs_A_better_cmae"] = float(win)
            paired[spec][g] = res

    out = {"targets_sha256": T.get("sha256_run_ids"), "n_targets": len(ids), "groups": {g: len(v) for g, v in groups.items()},
           "table": table, "paired": paired, "floors": floors, "problems": problems, "per_run": runs, "meta": meta}
    (od / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    (od / "report.md").write_text(render(out))
    print(render(out)[:6000])


def _f(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def render(o: dict) -> str:
    names = list(o["table"])
    order = ["all", "ncpl", "marin", "marin|32x1024", "marin|32x1536", "steplaw", "steplaw|13x1280", "steplaw|16x2048",
             "nanochat", "nanochat|18x1152", "nanochat|24x1536", "nanochat|18x1152|short", "nanochat|18x1152|long",
             "nanochat|24x1536|short", "nanochat|24x1536|long"]
    L = ["Val (public; the models may have seen these runs in pretraining). Curve MAE over the last 90% (nats), each run "
         "weighs 1; 'all' and 'ncpl' (Marin+StepLaw) are macro over sources. 95% bootstrap CIs over runs (2,000); paired "
         "differences also with a bootstrap over sessions (whole batches of 10 runs resampled), which is the honest interval for "
         "LLM cells because runs of one session share one strategy. "
         "Seed floor = mean |y1-y2|/2 over re-run / seed pairs of the source (own re-runs plus the v1 fleet's seed pairs of "
         "the same pipeline as a proxy; see floors.json); config-ambiguity floor = same over runs whose config.json is identical "
         "but whose run names (hidden hyperparameters) differ. 'CMAE - floor' uses the seed floor.", ""]
    for g in order:
        rows = [(n, o["table"][n].get(g)) for n in names if o["table"][n].get(g)]
        if not rows:
            continue
        fl = rows[0][1]["floor"]
        fl_s = (f"seed floor CMAE {_f(fl['floor_cmae'])} / FMAE {_f(fl['floor_fmae'])} ({fl['n_pairs']} pairs)"
                if fl else "seed floor n/a (no replicate runs)")
        if fl and fl.get("ambiguity_cmae") is not None:
            fl_s += f"; config-ambiguity floor CMAE {_f(fl['ambiguity_cmae'])} ({fl['ambiguity_n']} pairs)"
        L += [f"### {g} (n = {o['groups'][g]}; {fl_s})", "",
              "| predictor | n | Curve MAE [95% CI] | Final MAE [95% CI] | final rho | CMAE - floor | |level| / shape / signed level |",
              "|---|---|---|---|---|---|---|"]
        for n, r in sorted(rows, key=lambda x: x[1]["cmae"]):
            ex = _f(r["cmae"] - fl["floor_cmae"]) if fl else "n/a"
            L.append(f"| {n} | {r['n']}/{r['n_group']} | {_f(r['cmae'])} [{_f(r['cmae_ci'][0])}, {_f(r['cmae_ci'][1])}] | "
                     f"{_f(r['fmae'])} [{_f(r['fmae_ci'][0])}, {_f(r['fmae_ci'][1])}] | {_f(r.get('frho'), 2)} | {ex} | "
                     f"{_f(r['abs_level'])} / {_f(r['shape'])} / {r['mean_signed_level']:+.4f} |")
        L.append("")
    if o["paired"]:
        L += ["### Paired differences A - B (negative = A better)", "",
              "| A : B | group | n | Curve MAE diff [95% CI over runs] | verdict | [95% CI over sessions] | verdict (sessions) | "
              "Final MAE diff [95% CI over runs] | verdict | runs A better |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for spec, gg in o["paired"].items():
            for g in order:
                if g not in gg:
                    continue
                r = gg[g]
                c, f = r["cmae"], r["fmae"]
                cs = c.get("ci95_session")
                cs_s = f"[{cs[0]:+.4f}, {cs[1]:+.4f}] | {c['verdict_session']}" if cs else "n/a | n/a"
                L.append(f"| {spec} | {g} | {r['n']} | {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['verdict']} | "
                         f"{cs_s} | {f['diff']:+.4f} [{f['ci95'][0]:+.4f}, {f['ci95'][1]:+.4f}] | {f['verdict']} | {r['frac_runs_A_better_cmae']:.0%} |")
        L.append("")
    strata = sorted(g for g in o["groups"] if g.count("|") >= 2 and not (g.startswith("nanochat|") and g.endswith("|short")))
    if strata:
        L += ["### Per stratum: Curve MAE (n)", "", "| stratum | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for g in strata:
            L.append(f"| {g} | " + " | ".join(f"{_f(o['table'][n][g]['cmae'])} ({o['table'][n][g]['n']})" if g in o["table"][n] else "-"
                                              for n in names) + " |")
        L.append("")
    bad = {n: p for n, p in o["problems"].items() if p["runs"]}
    if bad:
        L += ["### Not covered", ""] + [f"- {n}: {len(p['runs'])} runs ({sorted(set(p['runs'].values()))[:3]})" for n, p in bad.items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
