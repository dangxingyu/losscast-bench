#!/usr/bin/env python3
"""Build docs/index.html (the project page) from public data and docs/pagegen/page_data.json.

    python docs/pagegen/build_page.py                # writes docs/index.html
    python docs/pagegen/build_page.py --out /tmp/x.html

page_data.json holds only public numbers (val results, aggregate fleet counts, public calibration curves,
LLM-pilot aggregates). Hidden test configs or curves must never be put in it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from svgchart import hbar_figure, line_figure, vbar_figure  # noqa: E402

C = {  # fixed colour codes, used on every figure
    "truth": "#1f2430", "ncpl": "#7c3aed", "clean": "#2563eb", "v0": "#9ca3af", "llm_t0": "#f59e0b",
    "llm_t1": "#ea580c", "ref": "#0f766e", "floor": "#dc2626",
    "src_marin": "#2563eb", "src_steplaw": "#0f766e", "src_nanochat": "#c2410c",
}
SERIES_COLORS = ["#2563eb", "#0f766e", "#c2410c", "#7c3aed", "#db2777", "#4b5563"]


def T(en: str, zh: str | None = None) -> str:
    """Bilingual inline text. zh falls back to en."""
    zh = zh if zh is not None else en
    if en == zh:
        return en
    return f'<span class="en">{en}</span><span class="zh">{zh}</span>'


def P(en: str, zh: str | None = None, cls: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    if zh is None:
        return f"<p{c}>{en}</p>"
    return f'<p class="en {cls}">{en}</p><p class="zh {cls}">{zh}</p>'


def fmt(v, nd=4, pct=False, dash="pending"):
    if v is None:
        return f'<span class="pending">{dash}</span>'
    if pct:
        return f"{100*v:.1f}%"
    return f"{v:.{nd}f}"


# ---------------------------------------------------------------- public data -------------------------------

def load_run(split: str, rid: str):
    d = os.path.join(ROOT, "data", split, rid)
    cfg = json.load(open(os.path.join(d, "config.json")))
    L = json.load(open(os.path.join(d, "losses.json")))
    steps = sorted(int(k) for k in L)
    return cfg, steps, [L[str(s)] for s in steps]


def tokens_at(cfg, steps):
    bt = cfg["data"]["batch_tokens"]
    return [s * bt for s in steps]


def source_of(rid: str) -> str:
    if rid.startswith("ncpl_marin"):
        return "marin"
    if rid.startswith("ncpl_steplaw"):
        return "steplaw"
    if rid.startswith("nanochat"):
        return "nanochat"
    return "other"


def fig_task(preds: dict) -> str:
    """Figure 1: example validation curves from the three public sources (+ predictions if given)."""
    val = sorted(os.listdir(os.path.join(ROOT, "data", "val")))
    panels = []
    # Marin 1.2B, 24B tokens, four optimizers
    want = [("adamw", "AdamW"), ("nadamw", "NAdamW"), ("muon", "Muon"), ("soapeweightf32", "SOAP")]
    series = []
    for i, (key, lab) in enumerate(want):
        cand = [r for r in val if re.match(rf"ncpl_marin_sweep-1\.2b-24B-{key}[0-9a-f]{{6}}lr", r)]
        if not cand:
            continue
        rid = cand[0]
        cfg, st, ys = load_run("val", rid)
        xs = tokens_at(cfg, st)
        keep = [(x, y) for x, y in zip(xs, ys) if x > 0]
        series.append({"label": lab, "color": SERIES_COLORS[i], "x": [a for a, _ in keep], "y": [b for _, b in keep]})
        if rid in preds:
            ps = sorted((int(k), v) for k, v in preds[rid].items())
            series.append({"color": SERIES_COLORS[i], "dash": "4 3", "width": 1.3,
                           "x": [s * cfg["data"]["batch_tokens"] for s, _ in ps if s > 0], "y": [v for s, v in ps if s > 0]})
    panels.append({"title": ("Marin, 1.2B params, 24B tokens", "Marin，12 亿参数，240 亿 token"),
                   "xlabel": ("tokens", "token 数"), "ylabel": ("C4-en eval loss (nats)", "C4-en 验证损失 (nats)"),
                   "yrange": (2.8, 4.0), "series": series})
    # StepLaw 908M, bs64, 2B tokens, learning-rate sweep
    series = []
    lrs = ["4.883e-04", "9.766e-04", "1.953e-03", "3.906e-03"]
    for i, lr in enumerate(lrs):
        rid = f"ncpl_steplaw_step2v2_0618_h2048_ffnh8192_numh16_numl16_lr{lr}_bs64_ti30517_mlr1e-5"
        if rid not in val:
            continue
        cfg, st, ys = load_run("val", rid)
        series.append({"label": f"lr {float(lr):.1e}", "color": SERIES_COLORS[i], "x": tokens_at(cfg, st), "y": ys})
        if rid in preds:
            ps = sorted((int(k), v) for k, v in preds[rid].items())
            series.append({"color": SERIES_COLORS[i], "dash": "4 3", "width": 1.3,
                           "x": [s * cfg["data"]["batch_tokens"] for s, _ in ps], "y": [v for _, v in ps]})
    panels.append({"title": ("StepLaw, 908M params, 2B tokens", "StepLaw，9.08 亿参数，20 亿 token"),
                   "xlabel": ("tokens", "token 数"), "ylabel": ("training loss (nats)", "训练损失 (nats)"),
                   "yrange": (2.3, 3.6), "series": series})
    # nanochat d24, matrix-lr sweep
    series = []
    for i, mlr in enumerate(["0.01", "0.02", "0.04", "0.08"]):
        cand = [r for r in val if r.startswith(f"nanochat_d24_mlr{mlr}_wd0.1_wr0.5")]
        if not cand:
            cand = [r for r in val if r.startswith(f"nanochat_d24_mlr{mlr}_")]
        if not cand:
            continue
        rid = cand[0]
        cfg, st, ys = load_run("val", rid)
        keep = [(x, y) for x, y in zip(tokens_at(cfg, st), ys) if x > 0]
        series.append({"label": f"matrix lr {mlr}", "color": SERIES_COLORS[i],
                       "x": [a for a, _ in keep], "y": [b for _, b in keep]})
    panels.append({"title": ("nanochat d24, 5-minute runs", "nanochat d24，5 分钟训练"),
                   "xlabel": ("tokens", "token 数"), "ylabel": ("training loss (nats)", "训练损失 (nats)"),
                   "yrange": (3.0, 6.0), "series": series, "legend_pos": "bl"})
    return line_figure(panels, width=880, height=300)


def weighting_stats():
    """Runs and pooled (run, step) points per source in val."""
    runs, pts = {}, {}
    vdir = os.path.join(ROOT, "data", "val")
    for rid in os.listdir(vdir):
        s = source_of(rid)
        n = len(json.load(open(os.path.join(vdir, rid, "losses.json"))))
        runs[s] = runs.get(s, 0) + 1
        pts[s] = pts.get(s, 0) + n
    return runs, pts


def fig_weighting(runs, pts) -> str:
    order = ["marin", "steplaw", "nanochat"]
    tr, tp = sum(runs.get(s, 0) for s in order), sum(pts.get(s, 0) for s in order)
    labels = ["Marin", "StepLaw", "nanochat"]
    return vbar_figure(
        labels,
        [{"label": "share of runs (v1 weight)", "color": C["clean"], "values": [100 * runs[s] / tr for s in order]},
         {"label": "share of pooled points (v0 weight)", "color": C["v0"], "values": [100 * pts[s] / tp for s in order]}],
        width=880, height=260, ylabel="% of val", value_fmt=lambda v: f"{v:.0f}%")


def dup_group_stats():
    """Public Marin runs whose recorded configs are identical: half pairwise final-loss differences."""
    import itertools
    groups = {}
    for split in ("train", "val"):
        d = os.path.join(ROOT, "data", split)
        for rid in os.listdir(d):
            if not rid.startswith("ncpl_marin"):
                continue
            cfg = json.load(open(os.path.join(d, rid, "config.json")))
            cfg.pop("run_id", None)
            groups.setdefault(json.dumps(cfg, sort_keys=True), []).append((split, rid))
    halves, n_groups, n_runs = [], 0, 0
    for g in groups.values():
        if len(g) < 2:
            continue
        n_groups += 1
        n_runs += len(g)
        finals = []
        for split, rid in g:
            L = json.load(open(os.path.join(ROOT, "data", split, rid, "losses.json")))
            finals.append(L[str(max(int(k) for k in L))])
        halves += [abs(a - b) / 2 for a, b in itertools.combinations(finals, 2)]
    halves.sort()
    return {"n_groups": n_groups, "n_runs": n_runs, "n_pairs": len(halves), "halves": halves,
            "median": halves[len(halves) // 2], "mean": sum(halves) / len(halves),
            "p90": halves[int(0.9 * len(halves))]}


def fig_dup(st) -> str:
    edges = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 10]
    labels = ["<0.001", "0.001-0.002", "0.002-0.005", "0.005-0.01", "0.01-0.02", "0.02-0.05", "0.05-0.1", ">0.1"]
    n = len(st["halves"])
    vals = [100 * sum(1 for h in st["halves"] if lo <= h < hi) / n for lo, hi in zip(edges, edges[1:])]
    return vbar_figure(labels, [{"label": "share of pairs", "color": C["clean"], "values": vals}],
                       width=880, height=250, ylabel="% of pairs", value_fmt=lambda v: f"{v:.0f}%")


# ---------------------------------------------------------------- results figures ---------------------------

def fig_val_bars(vr: dict) -> str:
    """Final-loss MAE on the NCPL-OOD val runs, per source; NCPL (paper / ours), baselines clean, v0 val-selected."""
    rows = vr["methods"]
    panels = []
    for src, title in (("marin", "Marin (415 runs > 430M)"), ("steplaw", "StepLaw (694 runs > 430M)")):
        pr = []
        for m in rows:
            v = m.get(src)
            pr.append({"label": m["label"], "value": v, "color": C[m["kind"]] if m["kind"] in C else C["clean"],
                       "pattern": m["kind"] == "v0", "note": m.get("note_" + src, "")})
        panels.append({"title": title, "rows": pr, "xlabel": "final-loss MAE (nats)",
                       "xmax": vr.get("xmax", {}).get(src)})
    return hbar_figure(panels, width=880, label_w=270, value_fmt=lambda v: f"{v:.4f}", tick_fmt=lambda v: f"{v:.3f}")


def fig_llm(llm: dict) -> str:
    rows = llm["rows"]
    pr = [{"label": r["label"], "value": r.get("curve_mae"), "color": C.get(r.get("kind", "clean"), C["clean"]),
           "note": r.get("note", "")} for r in rows]
    pf = [{"label": r["label"], "value": r.get("final_mae"), "color": C.get(r.get("kind", "clean"), C["clean"])}
          for r in rows]
    return hbar_figure([{"title": "curve MAE, last 90% (nats)", "rows": pr},
                        {"title": "final-loss MAE (nats)", "rows": pf}], width=880, label_w=250,
                       value_fmt=lambda v: f"{v:.4f}", tick_fmt=lambda v: f"{v:.2f}")


def fig_seed_pairs(pairs: list[dict]) -> str:
    panels = []
    for p in pairs[:3]:
        s = [{"label": "seed 1", "color": C["clean"], "x": p["seed1"]["tokens"], "y": p["seed1"]["loss"]},
             {"label": "seed 2", "color": C["ncpl"], "x": p["seed2"]["tokens"], "y": p["seed2"]["loss"], "dash": "5 3"}]
        panels.append({"title": p["title"], "xlabel": "tokens", "ylabel": "eval loss (nats)",
                       "yrange": tuple(p["yrange"]) if p.get("yrange") else None, "series": s})
    return line_figure(panels, width=880, height=280)


# ---------------------------------------------------------------- page ---------------------------------------

CSS = """
:root{--ink:#1f2430;--muted:#5b6374;--line:#e3e6ee;--paper:#fcfcfa;--panel:#f3f4f1;--accent:#2563eb}
*{box-sizing:border-box}
html[data-lang=en] .zh{display:none} html[data-lang=zh] .en{display:none}
body{margin:0;background:var(--paper);color:var(--ink);font-family:Charter,"Bitstream Charter","Sitka Text",Cambria,Georgia,serif;font-size:18px;line-height:1.62}
html[data-lang=zh] body{font-family:"Noto Serif SC","Source Han Serif SC","Songti SC",Georgia,serif}
.col{max-width:700px;margin:0 auto;padding:0 20px}
.wide{max-width:920px;margin:18px auto 26px;padding:0 20px}
header{padding:56px 0 8px}
h1{font-size:40px;line-height:1.15;margin:0 0 14px;letter-spacing:-.01em}
.dek{font-size:20px;color:var(--muted);margin:0 0 18px}
.byline{font:14px/1.4 ui-sans-serif,system-ui,sans-serif;color:var(--muted)}
.byline a{color:var(--muted)}
h2{font-size:27px;margin:46px 0 10px;line-height:1.25}
h3{font-size:20px;margin:28px 0 6px}
a{color:var(--accent)}
.tldr{background:var(--panel);border-left:3px solid var(--ink);padding:16px 22px;margin:26px 0}
.tldr h2{margin:0 0 6px;font-size:17px;font:600 14px/1.4 ui-sans-serif,system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase}
.tldr p{margin:8px 0}
figure{margin:0}
figcaption{font:14px/1.5 ui-sans-serif,system-ui,sans-serif;color:var(--muted);margin-top:8px;max-width:880px}
figcaption b{color:var(--ink)}
table{border-collapse:collapse;width:100%;font:14px/1.45 ui-sans-serif,system-ui,sans-serif;margin:14px 0 6px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{font-weight:600;border-bottom:1.5px solid var(--ink)}
td.n,th.n{text-align:right}
.tag{display:inline-block;font:12px/1.3 ui-sans-serif,system-ui,sans-serif;padding:1px 6px;border-radius:3px;background:#eef2ff;color:#3730a3}
.tag.v0{background:#f3f4f6;color:#4b5563}.tag.ncpl{background:#f3e8ff;color:#6b21a8}.tag.llm{background:#fff7ed;color:#9a3412}
.pending{color:#9a3412;font-style:italic}
.note{font:14px/1.5 ui-sans-serif,system-ui,sans-serif;color:var(--muted)}
code{font:15px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:#f1f2ee;padding:1px 4px;border-radius:3px}
pre{background:#f1f2ee;padding:12px 14px;overflow-x:auto;font:13.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.langbtn{position:fixed;top:14px;right:16px;font:13px ui-sans-serif,system-ui,sans-serif;background:#fff;border:1px solid var(--line);border-radius:4px;padding:4px 10px;cursor:pointer;z-index:5}
.refs{font-size:15px}.refs li{margin:4px 0}
sup a{text-decoration:none}
footer{margin:60px 0 40px;font:13px ui-sans-serif,system-ui,sans-serif;color:var(--muted)}
@media (max-width:720px){h1{font-size:31px}body{font-size:17px}}
"""

JS = """
(function(){var k='losscast-lang';var l=localStorage.getItem(k)||'en';document.documentElement.setAttribute('data-lang',l);
var b=document.getElementById('langbtn');function lab(){b.textContent=document.documentElement.getAttribute('data-lang')==='en'?'中文':'English';}
lab();b.addEventListener('click',function(){var n=document.documentElement.getAttribute('data-lang')==='en'?'zh':'en';
document.documentElement.setAttribute('data-lang',n);localStorage.setItem(k,n);lab();});})();
"""


def table(head: list[str], rows: list[list[str]], num_cols=()) -> str:
    th = "".join(f'<th class="n">{h}</th>' if i in num_cols else f"<th>{h}</th>" for i, h in enumerate(head))
    trs = []
    for r in rows:
        trs.append("<tr>" + "".join(f'<td class="n">{c}</td>' if i in num_cols else f"<td>{c}</td>"
                                     for i, c in enumerate(r)) + "</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def build(data: dict) -> str:
    from content import page_body  # page text lives in content.py
    runs, pts = weighting_stats()
    dup = dup_group_stats()
    figs = {
        "dup": fig_dup(dup),
        "task": fig_task(data.get("fig1_preds", {})),
        "weighting": fig_weighting(runs, pts),
        "val": fig_val_bars(data["val_final"]) if data.get("val_final") else "",
        "llm": fig_llm(data["llm"]) if data.get("llm", {}).get("rows") else "",
        "seeds": fig_seed_pairs(data["seed_pairs"]) if data.get("seed_pairs") else "",
    }
    body = page_body(data, figs, {"runs": runs, "pts": pts, "dup": dup}, T=T, P=P, fmt=fmt, table=table)
    return f"""<!doctype html>
<html lang="en" data-lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LossCast-Bench: predicting a pretraining loss curve from its recipe</title>
<meta name="description" content="A benchmark for predicting LLM pretraining loss curves from the full training recipe, with a hidden test of new two-seed runs, an LLM-predictor track and a clean data fleet.">
<style>{CSS}</style>
</head>
<body>
<button class="langbtn" id="langbtn" type="button">中文</button>
{body}
<script>{JS}</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "page_data.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "index.html"))
    a = ap.parse_args()
    data = json.load(open(a.data)) if os.path.exists(a.data) else {}
    out = build(data)
    deny = ("/scr/", "s3://", "gs://", "private/") + tuple(x for x in os.environ.get("LC_PAGE_DENY", "").split(",") if x)
    bad = [s for s in deny if s in out]
    if bad:
        sys.exit(f"refusing to write: internal strings in page: {bad}")
    open(a.out, "w").write(out)
    print(f"wrote {a.out} ({len(out)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
