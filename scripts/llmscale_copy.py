#!/usr/bin/env python3
"""Which public curves did each LLM prediction copy? (numpy; run where CPU work is allowed)

    python scripts/llmscale_copy.py --data-dir DATA --extract sessions_extract.json --sessions-preds DIR \
        --report report.json --nearest nearest_trainonly.neighbours.json -o copy.json

For every (session, target): over all public runs the session could see (same tokenizer and eval set as
the target; T1 agents read curves inside scripts, so reads via the Read tool are only recorded), map the run's curve onto the target's steps by fraction of training
(t / total_steps) and fit the prediction p(t) on the scored tail as
    shift copy:  p = nb + c             residual r_shift = std(p - nb)
    affine copy: p = a + b * nb         residual r_aff
The neighbour with the smallest r_shift is the "copied" curve. A prediction counts as a shifted copy if
r_shift < 0.003 nats (about the seed floor) and as an affine copy if r_aff < 0.003. For the copied neighbour
we record how its config differs from the target (size, optimizer, lr, batch, tokens, schedule), whether
it is the feature-nearest public run (llmtrack.nearest), the offset c, and the target's curve error.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

import numpy as np

THR = 0.003


def load(p: Path):
    return json.loads(p.read_text())


def curve_at(losses: dict[int, float], T_nb: int, fracs: np.ndarray) -> np.ndarray:
    steps = sorted(losses)
    xs = np.array(steps, float)
    ys = np.array([losses[s] for s in steps])
    return np.interp(fracs * T_nb, xs, ys)


def cfg_diff(t: dict, n: dict) -> dict:
    tm, nm = t["model"], n["model"]
    to, no = t["optimizer"], n["optimizer"]
    td, nd = t["data"], n["data"]
    ts, ns = t["schedule"], n["schedule"]
    r = lambda a, b: (a / b) if a and b else None
    return {"same_arch": (tm["n_layers"], tm["d_model"]) == (nm["n_layers"], nm["d_model"]),
            "depth_ratio": r(tm["n_layers"], nm["n_layers"]), "width_ratio": r(tm["d_model"], nm["d_model"]),
            "same_optimizer": to.get("name") == no.get("name"), "lr_ratio": r(to.get("lr"), no.get("lr")),
            "wd_same": to.get("weight_decay") == no.get("weight_decay"),
            "batch_ratio": r(td.get("batch_tokens"), nd.get("batch_tokens")),
            "tokens_ratio": r(td.get("tokens_total"), nd.get("tokens_total")),
            "steps_ratio": r(ts.get("total_steps"), ns.get("total_steps")),
            "same_schedule": ts.get("lr_schedule") == ns.get("lr_schedule"),
            "same_warmup": ts.get("warmup_steps") == ns.get("warmup_steps")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--sessions-preds", required=True, help="dir with <session>.json predictions (run-id keyed)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--nearest", required=True)
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    ex = load(Path(a.extract))
    rep = load(Path(a.report))
    nearest = load(Path(a.nearest))
    cache = {}

    def run(split, rid):
        k = (split, rid)
        if k not in cache:
            d = data / split / rid
            cache[k] = (load(d / "config.json"), {int(s): float(v) for s, v in load(d / "losses.json").items()})
        return cache[k]

    # candidate pool: every public run (train; + val minus the batch for val-public cells) with the target's
    # tokenizer and eval set; curves mapped onto the target's tail steps by fraction of training
    pool = {}
    for split in ("train", "val"):
        for d in sorted((data / split).iterdir()):
            if (d / "losses.json").exists():
                c, _ = run(split, d.name)
                pool.setdefault((c["data"].get("tokenizer"), c["data"].get("eval_dataset")), []).append((split, d.name))
    tgt_cache = {}

    def target_mats(rid):
        if rid in tgt_cache:
            return tgt_cache[rid]
        tcfg, ty = run("val", rid)
        T = tcfg["schedule"].get("total_steps") or max(ty)
        steps = sorted(ty)
        tail = np.array([st for st in steps if st >= 0.1 * T] or [steps[-1]], float)
        cands = [x for x in pool[(tcfg["data"].get("tokenizer"), tcfg["data"].get("eval_dataset"))] if x[1] != rid]
        NB = np.empty((len(cands), len(tail)))
        for i, (sp, cid) in enumerate(cands):
            c, cy = run(sp, cid)
            NB[i] = curve_at(cy, c["schedule"].get("total_steps") or max(cy), tail / T)
        y = np.array([ty[int(st)] for st in tail])
        tgt_cache[rid] = (tcfg, tail, cands, NB, y)
        return tgt_cache[rid]

    out = []
    for s in ex:
        pp = Path(a.sessions_preds) / f"{s['session']}.json"
        if not pp.exists():
            continue
        preds = {r["run_id"]: {int(k): v for k, v in r["predictions"].items()} for r in load(pp)["runs"]}
        read = {(x["split"], x["run_id"]) for x in s["public_losses_read"]}
        batch = set(s["targets"].values())
        allowed_splits = set(s.get("public") or ["train"])
        cell = s["cell"]
        for req, rid in s["targets"].items():
            if rid not in preds:
                continue
            tcfg, tail, cands, NB, y = target_mats(rid)
            keep = np.array([sp in allowed_splits and cid not in batch for sp, cid in cands])
            p = np.array([preds[rid][int(st)] for st in tail])
            D = p[None, :] - NB
            r_shift = np.where(keep, D.std(axis=1), np.inf)
            pc, Nc = p - p.mean(), NB - NB.mean(axis=1, keepdims=True)
            cov = Nc @ pc / len(p)
            var = (Nc ** 2).mean(axis=1)
            r_aff = np.where(keep, np.sqrt(np.maximum(pc.var() - cov ** 2 / np.maximum(var, 1e-12), 0)), np.inf)
            i, j = int(np.argmin(r_shift)), int(np.argmin(r_aff))
            sp, cid = cands[i]
            ncfg, _ = run(sp, cid)
            e = rep["per_run"].get(cell, {}).get(rid, {}).get("e")
            nn = nearest.get(rid, {}).get("neighbour")
            best = {"neighbour": f"{sp}/{cid}", "r_shift": float(r_shift[i]), "offset": float(D[i].mean()),
                    "read_via_tool": (sp, cid) in read, "nb_error_vs_truth": float(np.mean(np.abs(NB[i] - y))),
                    "diff": cfg_diff(tcfg, ncfg), "r_aff_best": float(r_aff[j]), "aff_neighbour": f"{cands[j][0]}/{cands[j][1]}",
                    "aff_slope": float(cov[j] / max(var[j], 1e-12))}
            # oracle: best shifted copy using the TRUE offset (how good copying the closest-shape curve could be)
            out.append({"session": s["session"], "cell": cell, "run_id": rid, "request": req,
                        "source": rep["meta"][rid]["source"], "size": rep["meta"][rid]["size"],
                        "stratum": rep["meta"][rid]["stratum"], "e": e, "n_read": len(read), "best": best,
                        "nearest_feature_run": nn, "copied_is_nearest": bool(nn and best["neighbour"] == nn),
                        "shift_copy": best["r_shift"] < THR, "affine_copy": best["r_aff_best"] < THR})
    Path(a.output).write_text(json.dumps(out, indent=1) + "\n")
    # summary
    from collections import defaultdict
    g = defaultdict(list)
    for r in out:
        g[(r["cell"], r["source"])].append(r)
    print("cell source n shift_copy affine_copy median_r_shift med_e(copy) med_e(other) same_arch same_opt")
    for k, rs in sorted(g.items()):
        cp = [r["e"] for r in rs if r["shift_copy"] and r["e"] is not None]
        ot = [r["e"] for r in rs if not r["shift_copy"] and r["e"] is not None]
        bb = [r["best"] for r in rs if r["best"]]
        print(k, len(rs), f"{np.mean([r['shift_copy'] for r in rs]):.2f}", f"{np.mean([r['affine_copy'] for r in rs]):.2f}",
              f"{np.median([b['r_shift'] for b in bb]) if bb else float('nan'):.4f}",
              f"{np.median(cp) if cp else float('nan'):.4f}", f"{np.median(ot) if ot else float('nan'):.4f}",
              f"{np.mean([b['diff']['same_arch'] for b in bb]) if bb else float('nan'):.2f}",
              f"{np.mean([b['diff']['same_optimizer'] for b in bb]) if bb else float('nan'):.2f}")


if __name__ == "__main__":
    main()
