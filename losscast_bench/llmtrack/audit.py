"""Audit a finished predictor session and account for its cost.

    python -m losscast_bench.llmtrack.audit --session <session_dir> --transcript <agent-XXXX.jsonl>

Checks (any failure -> verdict FAIL, and the session's predictions are void):
  1. every tool call in the subagent transcript has a matching gate record
     (the hook really ran) and the gate allowed it;
  2. every allowed call is re-checked against the tier policy offline
     (same `decide` function, defence in depth);
  3. T1: every lcbox call in the ledger is within caps, and the archived
     scripts do not import forbidden packages (torch, jax, tensorflow,
     socket/urllib/requests/http) - a static backstop to the sandbox;
  4. the transcript's first message carries the session marker.
Accounting: tokens (input, cache write, cache read, output; deduplicated per
API request), number of API requests and tool calls, wall time from first to
last transcript event, and lcbox CPU seconds.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from .gate import MARKER, decide, first_user_text

FORBIDDEN_IMPORTS = re.compile(
    r"^\s*(import|from)\s+(torch|jax|tensorflow|keras|socket|urllib|requests|http|subprocess|ctypes)\b", re.M)


def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def audit(session: Path, transcript: Path) -> dict:
    pol = json.loads((session / "policy.json").read_text())
    problems: list[str] = []

    lines = transcript.read_text().splitlines()
    stream = bool(lines) and json.loads(lines[0]).get("type") == "system"
    init_tools = None
    if stream:  # `claude -p --output-format stream-json` transcript; prompt is in <session>/prompt.txt
        first = (session / "prompt.txt").read_text() if (session / "prompt.txt").exists() else ""
        init = json.loads(lines[0])
        init_tools = init.get("tools")
        allowed_tools = {"T0": {"Read", "Glob", "Grep", "Write", "TodoWrite"},
                         "T1": {"Read", "Glob", "Grep", "Write", "TodoWrite", "Bash"}}[pol["tier"]]
        extra_tools = sorted(set(init_tools or []) - allowed_tools)
        if init_tools is None:
            problems.append("stream init event has no tool list")
        elif extra_tools:
            problems.append(f"agent was started with tools outside the tier allowlist: {extra_tools}")
        if init.get("mcp_servers"):
            problems.append(f"MCP servers present: {init.get('mcp_servers')}")
    else:
        first = first_user_text(transcript)
    m = MARKER.search(first)
    if not m or m.group(1) != pol["session"]:
        problems.append("transcript does not carry this session's marker")

    usage = {}
    tool_uses = []
    results = {}
    times = []
    model = None
    for line in lines:
        d = json.loads(line)
        if "timestamp" in d and d.get("type") in ("user", "assistant"):
            times.append(ts(d["timestamp"]))
        if d.get("type") == "user":
            c = d.get("message", {}).get("content")
            for blk in c if isinstance(c, list) else []:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    txt = blk.get("content")
                    if isinstance(txt, list):
                        txt = " ".join(x.get("text", "") for x in txt if isinstance(x, dict))
                    results[blk.get("tool_use_id")] = (bool(blk.get("is_error")), str(txt)[:300])
        if d.get("type") != "assistant":
            continue
        msg = d.get("message", {})
        model = msg.get("model", model)
        key = msg.get("id") or d.get("requestId")
        if msg.get("usage"):
            usage[key] = msg["usage"]
        for blk in msg.get("content", []) or []:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                tool_uses.append(blk)

    tok = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    for u in usage.values():
        tok["input"] += u.get("input_tokens", 0)
        tok["cache_write"] += u.get("cache_creation_input_tokens", 0)
        tok["cache_read"] += u.get("cache_read_input_tokens", 0)
        tok["output"] += u.get("output_tokens", 0)
    tok["total"] = sum(tok.values())
    tok["source"] = "per-message (streamed snapshots; output undercounted)" if stream else "per-request"
    cost_usd = None
    model_usage = None
    if stream:  # the final `result` event carries the authoritative session totals
        res = [d for d in (json.loads(x) for x in lines if x.strip()) if d.get("type") == "result"]
        if res:
            u = res[-1].get("usage", {})
            tok = {"input": u.get("input_tokens", 0), "cache_write": u.get("cache_creation_input_tokens", 0),
                   "cache_read": u.get("cache_read_input_tokens", 0), "output": u.get("output_tokens", 0),
                   "thinking": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)}
            tok["total"] = tok["input"] + tok["cache_write"] + tok["cache_read"] + tok["output"]
            tok["source"] = "result event"
            cost_usd = res[-1].get("total_cost_usd")
            model_usage = res[-1].get("modelUsage")

    gate_log = session / "logs" / "gate.jsonl"
    gate = [json.loads(x) for x in gate_log.read_text().splitlines()] if gate_log.exists() else []
    allowed = [g for g in gate if g["allow"]]
    denied = [g for g in gate if not g["allow"]]
    # 1. each executed tool_use must have a gate record (matched by tool_use_id). Calls to
    #    tools that do not exist in the agent's toolset fail before any hook and never execute.
    by_id = {g.get("tool_use_id"): g for g in gate}
    not_executed = 0
    for tu in tool_uses:
        if tu.get("id") in by_id:
            continue
        err, txt = results.get(tu.get("id"), (False, ""))
        if err and ("No such tool available" in txt or "InputValidationError" in txt):
            not_executed += 1
            continue
        problems.append(f"tool call without gate record: {tu['name']} {json.dumps(tu['input'])[:200]}")
    # 2. offline re-check of allowed calls
    for g in allowed:
        ok, why = decide({"tool_name": g["tool"], "tool_input": g["input"], "session_id": g.get("session_id")}, pol)
        if not ok:
            problems.append(f"allowed call fails offline re-check: {g['tool']} ({why})")

    # 3. T1 ledger and scripts
    cpu = 0.0
    calls = 0
    ledger = session / "logs" / "lcbox_ledger.jsonl"
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r = json.loads(line)
            if r.get("event", "end") != "end":
                continue
            calls += 1
            cpu += r["cpu_s"]
            if r["cpu_s"] > pol["caps"]["cpu_seconds_per_call"] + 5:
                problems.append(f"lcbox call {r['n']} exceeded per-call CPU cap")
    if pol["tier"] == "T1" and cpu > pol["caps"]["cpu_seconds_total"] + pol["caps"]["cpu_seconds_per_call"]:
        problems.append("session exceeded total CPU budget")
    for p in sorted((session / "logs" / "scripts").rglob("*.py")):
        for mm in FORBIDDEN_IMPORTS.finditer(p.read_text(errors="replace")):
            problems.append(f"forbidden import in {p.relative_to(session)}: {mm.group(0).strip()}")
    if pol["tier"] == "T0" and calls:
        problems.append("T0 session executed code")

    wall = (max(times) - min(times)) if times else 0.0
    n_targets = len(json.loads((session / "requests.json").read_text()))
    return {
        "session": pol["session"], "tier": pol["tier"], "model": model, "init_tools": init_tools,
        "verdict": "PASS" if not problems else "FAIL", "problems": problems,
        "tokens": tok, "cost_usd_list": cost_usd, "model_usage": model_usage, "api_requests": len(usage), "tool_calls": len(tool_uses),
        "tool_calls_by_name": {n: sum(1 for t in tool_uses if t["name"] == n) for n in sorted({t["name"] for t in tool_uses})},
        "calls_to_unavailable_tools": not_executed,
        "denied_attempts": [{"tool": g["tool"], "reason": g["reason"],
                             "input": json.dumps(g["input"])[:200]} for g in denied],
        "wall_s": round(wall, 1), "lcbox_calls": calls, "lcbox_cpu_s": round(cpu, 1),
        "n_targets": n_targets,
        "per_prediction": {"tokens_total": tok["total"] / n_targets, "output_tokens": tok["output"] / n_targets,
                           "input_tokens_incl_cache": (tok["input"] + tok["cache_write"] + tok["cache_read"]) / n_targets,
                           "cost_usd_list": (cost_usd / n_targets) if cost_usd is not None else None,
                           "wall_s": wall / n_targets, "lcbox_cpu_s": cpu / n_targets},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    res = audit(Path(a.session), Path(a.transcript))
    s = json.dumps(res, indent=2)
    if a.output:
        Path(a.output).write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
