"""Trivial reference for the LLM track: copy the curve of the nearest public run.

For each target, the pool is exactly what that target's session saw: the public splits minus the
session's targets and their siblings (same rule as bundle.py). Candidates must share the target's
tokenizer and eval_dataset (losses are only comparable then). Distance over standardized features:

    log N_nonembed, log tokens_total, log lr, log batch_tokens, weight_decay, warmup fraction,
    + 1.0 per mismatch of optimizer name, lr_schedule, activation

The neighbour's curve is mapped by fraction of training (t / total_steps) and linearly
interpolated; steps before the neighbour's first logged step take its first logged value.

    python -m losscast_bench.llmtrack.nearest --targets pilot_targets.json -o nearest.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

from ..schema import RunConfig
from .bundle import REPO, is_sibling, run_prefix


def feats(c: dict) -> tuple[list[float], tuple]:
    rc = RunConfig.from_dict({**c, "run_id": c.get("run_id", "x")})
    o, d, s = c["optimizer"], c["data"], c["schedule"]
    T = max(1, s.get("total_steps") or 1)
    num = [math.log(max(rc.model.n_params_approx, 1)), math.log(max(d.get("tokens_total") or 1, 1)),
           math.log(max(o.get("lr") or 1e-8, 1e-8)), math.log(max(d.get("batch_tokens") or 1, 1)),
           float(o.get("weight_decay") or 0.0), float(s.get("warmup_steps") or 0) / T]
    cat = (o.get("name"), s.get("lr_schedule"), c["model"].get("activation"))
    return num, cat


def interp_curve(losses: dict[int, float], T_nb: int, frac: float) -> float:
    steps = sorted(losses)
    x = frac * T_nb
    if x <= steps[0]:
        return losses[steps[0]]
    if x >= steps[-1]:
        return losses[steps[-1]]
    i = bisect.bisect_left(steps, x)
    s0, s1 = steps[i - 1], steps[i]
    w = (x - s0) / (s1 - s0)
    return losses[s0] * (1 - w) + losses[s1] * w


def predict(batches: list[list[str]], data_dir: Path, public_splits=("train", "val"), target_split="val"):
    pool = []
    for split in public_splits:
        for rd in sorted((data_dir / split).iterdir()):
            if (rd / "config.json").exists() and (rd / "losses.json").exists():
                c = json.loads((rd / "config.json").read_text())
                pool.append((split, rd.name, c, rd))
    out, neighbours = [], {}
    for batch in batches:
        tcfg = {r: json.loads((data_dir / target_split / r / "config.json").read_text()) for r in batch}
        tpre = {run_prefix(r) for r in batch}
        cand = [p for p in pool if p[1] not in tcfg and run_prefix(p[1]) not in tpre
                and not any(is_sibling(p[2], c) for c in tcfg.values())]
        for rid in batch:
            c = tcfg[rid]
            key = (c["data"].get("tokenizer"), c["data"].get("eval_dataset"))
            cs = [p for p in cand if (p[2]["data"].get("tokenizer"), p[2]["data"].get("eval_dataset")) == key]
            F = [feats(p[2]) for p in cs]
            k = len(F[0][0])
            mu = [sum(f[0][j] for f in F) / len(F) for j in range(k)]
            sd = [max(1e-9, math.sqrt(sum((f[0][j] - mu[j]) ** 2 for f in F) / len(F))) for j in range(k)]
            tn, tc = feats(c)
            best, bd = None, float("inf")
            for p, (n, cat) in zip(cs, F):
                dist = math.sqrt(sum(((n[j] - tn[j]) / sd[j]) ** 2 for j in range(k)))
                dist += sum(1.0 for a, b in zip(cat, tc) if a != b)
                if dist < bd:
                    best, bd = p, dist
            losses = {int(s): v for s, v in json.loads((best[3] / "losses.json").read_text()).items()}
            T_nb = best[2]["schedule"]["total_steps"]
            T = c["schedule"]["total_steps"]
            steps = sorted(int(s) for s in json.loads((data_dir / target_split / rid / "losses.json").read_text()))
            out.append({"run_id": rid, "predictions": {str(t): interp_curve(losses, T_nb, t / T) for t in steps}})
            neighbours[rid] = {"neighbour": f"{best[0]}/{best[1]}", "distance": round(bd, 3)}
    return out, neighbours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--public", default="train,val", help="public splits of the pool (train for train-only)")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    t = json.loads(Path(a.targets).read_text())
    preds, nb = predict(t["batches"], Path(a.data_dir), public_splits=tuple(a.public.split(",")))
    Path(a.output).write_text(json.dumps({"runs": preds}) + "\n")
    Path(a.output).with_suffix(".neighbours.json").write_text(json.dumps(nb, indent=2) + "\n")
    print(json.dumps(nb, indent=2))


if __name__ == "__main__":
    main()
