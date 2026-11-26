"""gate: Claude Code PreToolUse hook that enforces LLM-track tier boundaries.

Install in the runner's `.claude/settings.json`:

    {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command",
      "command": "/usr/bin/python3 -I <repo>/losscast_bench/llmtrack/gate.py --sessions-root <dir>"}]}]}}

How a call is attributed to a predictor session: Claude Code passes `agent_id`
for tool calls made by subagents. The gate opens that subagent's transcript
(`<transcript_dir>/<session_id>/subagents/agent-<agent_id>.jsonl`) and reads
the first user message, which the runner always starts with the line
`LC-SESSION: <name>`. The policy is then `<sessions_root>/<name>/policy.json`.
Calls by the main (runner) agent and by subagents without the marker pass
through untouched; a marked subagent whose policy cannot be loaded is denied
(fail-closed).

Rules (deny unless explicitly allowed):
  T0: Read/Grep/Glob with a path inside the bundle; Write/Edit inside out/; TodoWrite.
  T1: as T0, Write/Edit also inside work/; Bash only as `<lcbox> work/<x>.py [plain args]`
      (foreground, no shell metacharacters).
Every decision is appended to <session>/logs/gate.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

MARKER = re.compile(r"^LC-SESSION: ([A-Za-z0-9_.-]+)\s*$", re.M)
ARG = r"[A-Za-z0-9_./=:,+-]{1,200}"


def first_user_text(transcript: Path) -> str:
    with open(transcript) as f:
        for line in f:
            d = json.loads(line)
            if d.get("type") == "user":
                c = d.get("message", {}).get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                return c or ""
    return ""


def inside(path: str | None, root: Path) -> bool:
    if not path or not os.path.isabs(path):
        return False
    rp = os.path.realpath(path)
    return rp == str(root) or rp.startswith(str(root) + "/")


def decide(ev: dict, pol: dict) -> tuple[bool, str]:
    tool = ev.get("tool_name", "")
    ti = ev.get("tool_input", {}) or {}
    read_roots = [Path(os.path.realpath(r)) for r in pol["read_roots"]]
    write_files = {os.path.realpath(f) for f in pol.get("write_files", [])}
    write_roots = [Path(os.path.realpath(r)) for r in pol.get("write_roots", [])]
    tier = pol["tier"]

    if tool == "Read":
        fp = ti.get("file_path")
        # the agent's own oversized tool outputs, which Claude Code spills to
        # <config>/projects/<project>/<session_id>/tool-results/ and asks the agent to Read
        # (the spill dir's id differs from the hook's session_id under --no-session-persistence, so match
        # on this session's own project dir, derived from its unique run dir)
        tr_root = pol.get("tool_results_root")
        if tr_root and fp and pol.get("run_dir"):
            proj = Path(os.path.realpath(tr_root)) / re.sub(r"[^A-Za-z0-9]", "-", pol["run_dir"])
            rp = os.path.realpath(fp)
            if inside(fp, proj) and "/tool-results/" in rp[len(str(proj)):]:
                return True, "ok"
        return (any(inside(fp, r) for r in read_roots),
                "Read must target a file inside bundle/ or out/ (absolute path)")
    if tool in ("Grep", "Glob"):
        pat = ti.get("pattern", "") if tool == "Glob" else ti.get("glob", "") or ""
        if pat.startswith("/") or ".." in pat or pat.startswith("~"):
            return False, f"{tool} pattern/glob must be relative"
        return (any(inside(ti.get("path"), r) for r in read_roots),
                f"{tool} needs an explicit absolute path inside bundle/ or out/")
    if tool in ("Write", "Edit"):
        fp = ti.get("file_path")
        if not fp or not os.path.isabs(fp):
            return False, f"{tool} needs an absolute path"
        rp = os.path.realpath(fp)
        ok = rp in write_files or any(inside(fp, r) and rp != str(r) for r in write_roots)
        return ok, f"{tool} only to {sorted(write_files)}" + (" or under out/scratch/" if write_roots else "")
    if tool == "TodoWrite":
        return True, "ok"
    if tool == "Bash" and tier == "T1":
        cmd = (ti.get("command") or "").strip()
        if ti.get("run_in_background"):
            return False, "background shell not allowed"
        if re.fullmatch(rf"lc-sandbox python out/scratch/{ARG}\.py( {ARG})*", cmd) and ".." not in cmd:
            return True, "ok"
        return False, "T1 shell is only `lc-sandbox python out/scratch/<script>.py [plain args]`"
    return False, f"tool {tool} not allowed in tier {tier}"


def emit(allow: bool, reason: str) -> int:
    if not allow:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                 "permissionDecisionReason": f"[LossCast gate] {reason}"}}))
    return 0


def gate_fixed(ev: dict, policy_path: Path) -> int:
    """Standalone agent process (`claude -p --settings <session>/settings.json`): one policy for all calls."""
    try:
        pol = json.loads(policy_path.read_text())
        allow, reason = decide(ev, pol)
    except Exception as e:
        allow, reason, pol = False, f"gate error: {e!r}", None
    rec = {"t": time.time(), "agent_id": ev.get("agent_id"), "session_id": ev.get("session_id"),
           "tool_use_id": ev.get("tool_use_id"), "tool": ev.get("tool_name"), "input": ev.get("tool_input"),
           "allow": allow, "reason": None if allow else reason}
    logdir = policy_path.parent / "logs"
    logdir.mkdir(exist_ok=True)
    with open(logdir / "gate.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return emit(allow, reason)


def main() -> int:
    root = None
    if "--sessions-root" in sys.argv:
        root = Path(sys.argv[sys.argv.index("--sessions-root") + 1])
    ev = json.load(sys.stdin)
    if "--policy" in sys.argv:
        return gate_fixed(ev, Path(sys.argv[sys.argv.index("--policy") + 1]))
    agent_id = ev.get("agent_id")
    if not agent_id or root is None:
        return 0  # runner itself
    tpath = Path(ev.get("transcript_path", ""))
    sub = tpath.parent / ev.get("session_id", "") / "subagents" / f"agent-{agent_id}.jsonl"
    allow, reason, pol, name = False, "", None, None
    try:
        m = MARKER.search(first_user_text(sub))
        if not m:
            return 0  # not a predictor session
        name = m.group(1)
        pol = json.loads((root / name / "policy.json").read_text())
        allow, reason = decide(ev, pol)
    except Exception as e:  # fail closed for anything we cannot attribute safely
        if not sub.exists():
            reason = f"gate: cannot read subagent transcript ({e!r})"
        else:
            reason = f"gate error: {e!r}"
        allow = False
    rec = {"t": time.time(), "agent_id": agent_id, "session": name, "tool_use_id": ev.get("tool_use_id"),
           "tool": ev.get("tool_name"),
           "input": ev.get("tool_input"), "allow": allow, "reason": None if allow else reason}
    try:
        logdir = Path(pol["session_dir"]) / "logs" if pol else (root / "_gate_errors")
        logdir.mkdir(parents=True, exist_ok=True)
        with open(logdir / "gate.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass
    if allow:
        return 0
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                  "permissionDecisionReason": f"[LossCast gate] {reason}"}}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
