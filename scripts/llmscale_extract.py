#!/usr/bin/env python3
"""Extract a compact record of each LLM-track session for analysis (stdlib only, light).

    python scripts/llmscale_extract.py --sessions DIR -o sessions_extract.json [--glob 'T*-b??']

Per session: tier/model/cell/batch, audit verdict, validity, tokens/cost/wall/turns, tool calls by name,
public runs whose losses.json was read (in order) and the files they came from, code files read, Grep
patterns, T1 sandbox calls (script name, CPU-s, rc) and keyword flags of every archived script, denied
attempts, notes.md, the request -> run map.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

KEYWORDS = {
    "curve_fit": r"curve_fit|least_squares|minimize\(|optimize\.",
    "power_law": r"\*\*\s*\(?-|np\.power|power[_ ]?law|alpha|L_inf|Linf|irreducible",
    "sklearn": r"from sklearn|import sklearn",
    "gbm": r"GradientBoost|HistGradient|RandomForest|ExtraTrees",
    "gp": r"GaussianProcess",
    "linear_reg": r"LinearRegression|Ridge|Lasso|lstsq|polyfit|statsmodels",
    "knn": r"KNeighbors|nearest|argsort\(.*dist|distance",
    "interp": r"np\.interp|interp1d|UnivariateSpline|CubicSpline",
    "schedule_sim": r"cosine|warmup|lr_at|schedule",
    "param_count": r"n_params|param_count|12\s*\*\s*.*d_model|flops|FLOP",
    "writes_predictions": r"predictions\.json",
}


def text_of(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
    return json.dumps(c)


def extract(s: Path) -> dict:
    meta = json.loads((s / "meta.json").read_text())
    aud = json.loads((s / "audit.json").read_text()) if (s / "audit.json").exists() else {}
    fin = json.loads((s / "finalize.json").read_text()) if (s / "finalize.json").exists() else {}
    run_root = str(s / "run") + "/"
    rec = {"session": s.name, "cell": s.name.rsplit("-b", 1)[0], "batch": int(s.name.rsplit("-b", 1)[1]),
           "tier": meta["tier"], "model": meta.get("model"), "public": meta.get("public_splits"),
           "n_public_runs": meta.get("n_public_runs"), "targets": meta["targets"],
           "verdict": aud.get("verdict"), "valid": fin.get("valid"), "killed_by_cap": aud.get("killed_by_cap"),
           "tokens": aud.get("tokens"), "cost_usd": (aud.get("result_event") or {}).get("total_cost_usd"),
           "num_turns": (aud.get("result_event") or {}).get("num_turns"), "wall_s": aud.get("wall_s"),
           "tool_calls_by_name": aud.get("tool_calls_by_name"), "denied_attempts": aud.get("denied_attempts"),
           "lcbox_calls": aud.get("lcbox_calls"), "lcbox_cpu_s": aud.get("lcbox_cpu_s"), "problems": aud.get("problems"),
           "reads": [], "public_losses_read": [], "code_read": [], "greps": [], "writes": [], "texts": []}
    order = 0
    if (s / "transcript.jsonl").exists():
        for line in open(s / "transcript.jsonl"):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") != "assistant":
                continue
            for c in e.get("message", {}).get("content", []):
                if c.get("type") == "text" and c.get("text", "").strip():
                    rec["texts"].append(c["text"][:400])
                if c.get("type") != "tool_use":
                    continue
                order += 1
                name, inp = c.get("name"), c.get("input", {}) or {}
                path = inp.get("file_path") or inp.get("path") or ""
                rel = path.replace(run_root, "")
                if name == "Read":
                    rec["reads"].append(rel)
                    m = re.match(r"bundle/public/(train|val)/([^/]+)/(losses|config)\.json$", rel)
                    if m and m.group(3) == "losses":
                        rec["public_losses_read"].append({"split": m.group(1), "run_id": m.group(2), "order": order})
                    if rel.endswith(("model.py", "optimizer.py")):
                        rec["code_read"].append(rel)
                elif name == "Grep":
                    rec["greps"].append({"pattern": inp.get("pattern"), "path": rel})
                elif name == "Write":
                    rec["writes"].append(rel)
    scripts = []
    sd = s / "logs" / "scripts"
    seen = {}
    if sd.exists():
        for snap in sorted(sd.iterdir()):
            for p in sorted(snap.rglob("*.py")):
                src = p.read_text(errors="replace")
                key = (p.name, hash(src))
                if key in seen:
                    continue
                seen[key] = 1
                scripts.append({"snapshot": snap.name, "file": str(p.relative_to(snap)), "lines": src.count("\n"),
                                "flags": sorted(k for k, rx in KEYWORDS.items() if re.search(rx, src))})
    rec["scripts"] = scripts
    led = s / "logs" / "lcbox_ledger.jsonl"
    if led.exists():
        rec["sandbox_calls"] = [{k: r.get(k) for k in ("n", "script", "rc", "cpu_s", "wall_s", "wall_total_s", "timed_out", "infra_error")}
                                for r in map(json.loads, led.read_text().splitlines()) if r.get("event") == "end"]
    notes = s / "run" / "out" / "notes.md"
    rec["notes"] = notes.read_text(errors="replace")[:20000] if notes.exists() else None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--glob", default="*-b??")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    out = [extract(s) for s in sorted(Path(a.sessions).glob(a.glob)) if s.is_dir() and (s / "audit.json").exists()]
    Path(a.output).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} sessions")


if __name__ == "__main__":
    main()
