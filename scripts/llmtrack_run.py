#!/usr/bin/env python3
"""Run one LLM-track predictor session end to end (LLM_TRACK sections 1-3, 5).

    python scripts/llmtrack_run.py --session-root <dir> --name T0-b0 --tier T0 \
        --targets pilot_targets.json --batch 0 --model claude-opus-5-5

Steps:
  1. build the session (bundle, policy, gate settings) with losscast_bench.llmtrack.bundle;
  2. launch a fresh `claude -p` agent in <session>/run with an explicit built-in tool allowlist
     (`--tools`), the PreToolUse gate hook (`--settings <session>/settings.json`), no MCP servers,
     no user/project settings, no session persistence; T1 gets `lc-sandbox` on PATH;
  3. stream the agent's stream-json output to <session>/transcript.jsonl, meter tokens and wall
     time, and kill the agent when a cap is hit;
  4. validate out/predictions.json (fail-closed), map request ids back to run ids, write
     usage.json and audit.json (losscast_bench.llmtrack.audit).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from losscast_bench.llmtrack.bundle import build_session  # noqa: E402

TOOLS = {"T0": "Read,Glob,Grep,Write", "T1": "Read,Glob,Grep,Write,Bash"}
DISALLOWED = ["WebSearch", "WebFetch", "Agent", "Task", "NotebookEdit", "Skill", "SlashCommand",
              "RemoteTrigger", "PushNotification", "CronCreate", "CronDelete", "ScheduleWakeup", "Workflow"]

PROMPT = """LC-SESSION: {name}
You are a loss-curve predictor in the LossCast-Bench LLM-predictor track (tier {tier}).
Your working directory is {run}. Read {run}/bundle/TASK.md first and follow it exactly.
Use absolute paths under {run} for every file tool call. Write {run}/out/predictions.json
(complete, every request_id and every step) and {run}/out/notes.md before you finish.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", required=True, choices=["T0", "T1"])
    ap.add_argument("--targets", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--public", default="train,val", help="public splits in the bundle (train,val or train)")
    ap.add_argument("--claude", default="claude")
    ap.add_argument("--data-dir", default=None, help="data root (default: the repo's data/)")
    ap.add_argument("--link-public", action="store_true",
                    help="hard-link public files (only with --data-dir pointing at a frozen snapshot)")
    ap.add_argument("--sandbox-backend", default="local", choices=["local", "iris"], help="T1 sandbox backend")
    ap.add_argument("--iris-task-image", default=None, help="Iris backend: task image with the scientific stack")
    ap.add_argument("--dry-run", action="store_true", help="build the session only")
    ap.add_argument("--cap-scale", type=float, default=1.0, help="scale wall/token caps (smoke tests only)")
    ap.add_argument("--exclude-public", default=None,
                    help="regex on run ids: drop matching runs from the public pool (ablations; recorded in meta.json)")
    ap.add_argument("--input-token-cap", type=int, default=None,
                    help="override the input-token cap (incl. cache reads); recorded in meta.json caps")
    a = ap.parse_args()

    session = Path(a.session_root).resolve() / a.name
    t = json.loads(Path(a.targets).read_text())
    extra = {"data_dir": Path(a.data_dir)} if a.data_dir else {}
    meta = build_session(session, a.tier, t["batches"][a.batch], public_splits=tuple(a.public.split(",")),
                         request_prefix=f"b{a.batch}r", model=a.model, sandbox_backend=a.sandbox_backend,
                         link_public=a.link_public, iris_task_image=a.iris_task_image,
                         sandbox_venv=os.environ.get("LOSSCAST_SANDBOX_VENV") or
                         ("unused-iris-image" if a.sandbox_backend == "iris" else None),
                         cap_overrides={"input_tokens": a.input_token_cap} if a.input_token_cap else None,
                         exclude_public=a.exclude_public, **extra)
    pol = json.loads((session / "policy.json").read_text())
    if a.cap_scale != 1.0:
        for k in ("wall_seconds", "input_tokens", "output_tokens"):
            pol["caps"][k] = int(pol["caps"][k] * a.cap_scale)
        (session / "policy.json").write_text(json.dumps(pol, indent=2) + "\n")
        meta["caps"] = pol["caps"]
    run = Path(pol["run_dir"])
    prompt = PROMPT.format(name=a.name, tier=a.tier, run=run)
    (session / "prompt.txt").write_text(prompt)
    cmd = [shutil.which(a.claude) or a.claude, "-p", prompt, "--model", a.model, "--effort", a.effort,
           "--tools", TOOLS[a.tier], "--disallowedTools", *DISALLOWED,
           "--settings", str(session / "settings.json"), "--setting-sources", "project",
           "--strict-mcp-config", "--dangerously-skip-permissions", "--no-session-persistence",
           "--output-format", "stream-json", "--verbose"]
    meta.update(command=[c if c != prompt else "<prompt.txt>" for c in cmd], effort=a.effort)
    (session / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if a.dry_run:
        print(session)
        return 0
    claude_bin = shutil.which(a.claude)
    if not claude_bin:
        raise SystemExit(f"claude CLI not found: {a.claude}")

    # Fresh, independent agent: drop the parent session's Claude Code variables (auth comes from the
    # config dir); PATH = sandbox launcher (T1) + system dirs + the claude binary's dir.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CLAUDE_CODE_", "CLAUDECODE", "CLAUDE_EFFORT", "CLAUDE_PID"))}
    env["PATH"] = (str(session / "bin") + ":" if a.tier == "T1" else "") + "/usr/local/bin:/usr/bin:/bin:" + \
        str(Path(claude_bin).parent)
    # one T1 call (Iris queueing + up to 5 min run) must not hit Claude Code's default 2-minute Bash timeout
    env["BASH_DEFAULT_TIMEOUT_MS"] = env["BASH_MAX_TIMEOUT_MS"] = "600000"
    caps = pol["caps"]
    t0 = time.time()
    meta["start"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    usage: dict[str, dict] = {}
    killed = None
    result_event = None
    est_out = 0.0
    with open(session / "transcript.jsonl", "w") as tr, open(session / "logs" / "agent_stderr.txt", "w") as er:
        proc = subprocess.Popen(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=er, text=True, start_new_session=True)
        for line in proc.stdout:
            tr.write(line)
            tr.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "assistant":
                msg = ev.get("message", {})
                if msg.get("usage"):
                    usage[msg.get("id")] = msg["usage"]
                # streamed usage snapshots undercount output; meter output by content size as well
                est_out += len(json.dumps(msg.get("content", []))) / 3.5
            if ev.get("type") == "result":
                result_event = ev
            tin = sum(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                      + u.get("cache_creation_input_tokens", 0) for u in usage.values())
            tout = max(est_out, sum(u.get("output_tokens", 0) for u in usage.values()))
            over = (time.time() - t0 > caps["wall_seconds"] and "wall") or \
                (tin > caps["input_tokens"] and "input_tokens") or (tout > caps["output_tokens"] and "output_tokens")
            if over and killed is None:
                killed = over
                os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    wall = time.time() - t0
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["exit_code"] = proc.returncode
    meta["killed_by_cap"] = killed
    (session / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Audit + usage + validated predictions keyed by run_id.
    from losscast_bench.llmtrack.audit import audit
    from losscast_bench.llmtrack.finalize import finalize
    aud = audit(session, session / "transcript.jsonl")
    aud["runner_wall_s"] = round(wall, 1)
    aud["wall_s"] = round(wall, 1)
    aud["per_prediction"]["wall_s"] = wall / aud["n_targets"]
    aud["killed_by_cap"] = killed
    if result_event:
        aud["result_event"] = {k: result_event.get(k) for k in
                               ("subtype", "is_error", "duration_ms", "duration_api_ms", "num_turns",
                                "total_cost_usd", "usage")}
    (session / "audit.json").write_text(json.dumps(aud, indent=2) + "\n")
    fin = finalize(session)
    print(json.dumps({"session": a.name, "verdict": aud["verdict"], "valid": fin["valid"],
                      "tokens": aud["tokens"], "wall_s": round(wall, 1), "killed_by_cap": killed,
                      "errors": fin["errors"][:5]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
