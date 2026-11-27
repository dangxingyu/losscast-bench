#!/usr/bin/env python3
"""Per-cell behaviour and cost table from sessions_extract.json (stdlib only).

    python scripts/llmscale_behaviour.py --extract sessions_extract.json [--copy copy.json] -o behaviour.md
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def m(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", required=True)
    ap.add_argument("--copy", default=None)
    ap.add_argument("--scored", default=None, help="session_status.json: only sessions marked ok/cleared")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    ex = json.loads(Path(a.extract).read_text())
    if a.scored:
        ok = {k for k, v in json.loads(Path(a.scored).read_text()).items() if v in ("ok", "flagged-and-cleared")}
        ex = [s for s in ex if s["session"] in ok]
    cells = defaultdict(list)
    for s in ex:
        cells[s["cell"]].append(s)
    L = ["| cell | sessions | USD / prediction | wall s / prediction | input tok / pred (incl. cache) | output tok / pred | "
         "turns / session | Read / Grep / Write per session | public curves read via Read | code files read | "
         "sandbox calls / session | sandbox CPU-s / session | denied attempts |", "|---" * 13 + "|"]
    for c, ss in sorted(cells.items()):
        k = sum(len(s["targets"]) for s in ss)
        usd = sum(s["cost_usd"] or 0 for s in ss)
        tok_in = sum((s["tokens"] or {}).get("input", 0) + (s["tokens"] or {}).get("cache_read", 0)
                     + (s["tokens"] or {}).get("cache_write", 0) for s in ss)
        tok_out = sum((s["tokens"] or {}).get("output", 0) for s in ss)
        tc = lambda n: m([(s["tool_calls_by_name"] or {}).get(n, 0) for s in ss])
        L.append(f"| {c} | {len(ss)} | {usd / k:.3f} | {sum(s['wall_s'] or 0 for s in ss) / k:.0f} | {tok_in / k / 1e3:.0f}k | "
                 f"{tok_out / k / 1e3:.1f}k | {m([s['num_turns'] for s in ss]):.0f} | {tc('Read'):.0f} / {tc('Grep'):.0f} / {tc('Write'):.1f} | "
                 f"{m([len({x['run_id'] for x in s['public_losses_read']}) for s in ss]):.1f} | {m([len(s['code_read']) for s in ss]):.1f} | "
                 f"{m([s['lcbox_calls'] for s in ss]):.1f} | {m([s['lcbox_cpu_s'] for s in ss]):.0f} | "
                 f"{sum(len(s['denied_attempts'] or []) for s in ss)} |")
    L += ["", "T1 scripts: share of sessions whose archived scripts contain each technique (keyword scan):", "",
          "| cell | " + " | ".join(["curve_fit", "power_law", "sklearn", "gbm", "gp", "linear_reg", "knn", "interp",
                                     "schedule_sim", "param_count"]) + " |", "|---" * 11 + "|"]
    for c, ss in sorted(cells.items()):
        if not any(s["scripts"] for s in ss):
            continue
        fl = [set(f for x in s["scripts"] for f in x["flags"]) for s in ss]
        L.append(f"| {c} | " + " | ".join(f"{sum(k in f for f in fl) / len(ss):.0%}" for k in
                                          ["curve_fit", "power_law", "sklearn", "gbm", "gp", "linear_reg", "knn", "interp",
                                           "schedule_sim", "param_count"]) + " |")
    L += ["", "Denied attempts (all cells), by reason:", ""]
    cnt = Counter((d["tool"], d["reason"][:90]) for s in ex for d in (s["denied_attempts"] or []))
    L += [f"- {n} x {t}: {r}" for (t, r), n in cnt.most_common()]
    if a.copy:
        cp = json.loads(Path(a.copy).read_text())
        cp = [r for r in cp if r["session"] in {s["session"] for s in ex}]
        g = defaultdict(list)
        for r in cp:
            g[(r["cell"], r["source"])].append(r)
        L += ["", "Copy analysis (scripts/llmscale_copy.py): prediction vs the best-matching public curve mapped by training "
              "fraction; shift copy = std(p - nb) < 0.003 over the scored tail, affine copy = residual of p ~ a + b nb < 0.003.", "",
              "| cell | source | n | shift copy | affine copy | median std(p - nb) | copied = feature-nearest run | copied curve's own CMAE vs truth | "
              "CMAE of prediction | same optimizer | median tokens ratio | median lr ratio |", "|---" * 12 + "|"]
        for (c, src), rs in sorted(g.items()):
            b = [r["best"] for r in rs]
            L.append(f"| {c} | {src} | {len(rs)} | {m([r['shift_copy'] for r in rs]):.0%} | {m([r['affine_copy'] for r in rs]):.0%} | "
                     f"{st.median([x['r_shift'] for x in b]):.4f} | {m([r['copied_is_nearest'] for r in rs]):.0%} | "
                     f"{st.median([x['nb_error_vs_truth'] for x in b]):.3f} | {st.median([r['e'] for r in rs if r['e'] is not None]):.4f} | "
                     f"{m([x['diff']['same_optimizer'] for x in b]):.0%} | "
                     f"{st.median([x['diff']['tokens_ratio'] or 0 for x in b]):.2f} | {st.median([x['diff']['lr_ratio'] or 0 for x in b]):.2f} |")
    Path(a.output).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
