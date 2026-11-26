#!/usr/bin/env python3
"""Check losscast_bench.evaluation.ncpl_convert against NCPL's own processed confs, field by field.

    python scripts/check_ncpl_converter.py /path/to/Configuration-to-Performance-Scaling-Law/processed_data
Prints per field the number of public runs where our converted value differs (relative tol 1e-6 for numbers,
exact for strings and key order), with examples.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from losscast_bench.evaluation.ncpl_convert import to_ncpl  # noqa: E402

proc = Path(sys.argv[1])
repo = Path(__file__).resolve().parent.parent / "data"
bad, ex, n, order_bad, maxstep_bad = Counter(), defaultdict(list), Counter(), 0, 0
rel = defaultdict(list)
for src in ("marin", "steplaw"):
    for e in json.load(open(proc / f"{src}_processed_data.json")):
        rid = f"ncpl_{src}_{e['name']}"
        p = next((repo / sp / rid for sp in ("train", "val") if (repo / sp / rid).exists()), None)
        if p is None:
            continue
        cfg = json.load(open(p / "config.json"))
        conf, max_step = to_ncpl(cfg)
        n[src] += 1
        if list(conf) != list(e["conf"]):
            order_bad += 1
            ex["__order__"].append((rid, list(conf), list(e["conf"])))
        if max_step != e["max_step"]:
            maxstep_bad += 1
            ex["__max_step__"].append((rid, max_step, e["max_step"]))
        for k, v in e["conf"].items():
            w = conf.get(k)
            if isinstance(v, (int, float)) and isinstance(w, (int, float)) and not isinstance(v, bool):
                ok = abs(v - w) <= 1e-6 * max(1, abs(v)) and (type(v) is type(w) or k not in ("epsilon", "beta1", "beta2", "preconditioner_lr"))
                if v:
                    rel[(src, k)].append(abs(w - v) / abs(v))
            else:
                ok = v == w
            if not ok:
                bad[(src, k)] += 1
                if len(ex[(src, k)]) < 3:
                    ex[(src, k)].append((rid[:70], w, v))
print("runs checked", dict(n), "key-order mismatches", order_bad, "max_step mismatches", maxstep_bad)
for k in sorted(set(list(bad) + [x for x in rel])):
    r = rel.get(k, [0])
    print(f"{k[0]:8s} {k[1]:18s} mismatches {bad.get(k, 0):5d}   max rel diff {max(r):.2e}   e.g. {ex.get(k, [])[:2]}")
for k in ("__order__", "__max_step__"):
    if ex.get(k):
        print(k, ex[k][:2])
