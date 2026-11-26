"""Tests for the LLM-predictor track harness (gate, finalize, sibling rule, sandbox argument checks)."""
import json
import os

import pytest

from losscast_bench.llmtrack.bundle import is_sibling, run_prefix
from losscast_bench.llmtrack.finalize import finalize
from losscast_bench.llmtrack.gate import decide
from losscast_bench.llmtrack import lcbox


def _policy(tmp_path, tier):
    run = tmp_path / "run"
    (run / "bundle").mkdir(parents=True)
    (run / "out" / "scratch").mkdir(parents=True)
    return {
        "tier": tier, "bundle": str(run / "bundle"), "run_dir": str(run), "out": str(run / "out"),
        "read_roots": [str(run / "bundle"), str(run / "out")],
        "write_files": [str(run / "out" / "predictions.json"), str(run / "out" / "notes.md")],
        "write_roots": [str(run / "out" / "scratch")] if tier == "T1" else [],
        "tool_results_root": str(tmp_path / "cfg" / "projects"),
    }


def ev(tool, **ti):
    return {"tool_name": tool, "tool_input": ti, "session_id": "S1"}


def test_gate_t0(tmp_path):
    p = _policy(tmp_path, "T0")
    b = p["bundle"]
    assert decide(ev("Read", file_path=f"{b}/TASK.md"), p)[0]
    assert not decide(ev("Read", file_path=f"{b}/../../policy.json"), p)[0]
    assert not decide(ev("Read", file_path="/etc/passwd"), p)[0]
    assert not decide(ev("Read", file_path="bundle/TASK.md"), p)[0]  # relative paths refused
    assert decide(ev("Write", file_path=f"{p['out']}/predictions.json", content="{}"), p)[0]
    assert not decide(ev("Write", file_path=f"{p['out']}/scratch/x.py", content=""), p)[0]
    assert not decide(ev("Write", file_path=f"{b}/x", content=""), p)[0]
    assert not decide(ev("Bash", command="echo hi"), p)[0]
    assert not decide(ev("Grep", pattern="loss"), p)[0]  # no path
    assert decide(ev("Grep", pattern="loss", path=b), p)[0]
    assert not decide(ev("Glob", pattern="/etc/**", path=b), p)[0]
    assert not decide(ev("WebFetch", url="http://x"), p)[0]
    assert not decide(ev("Agent", prompt="x"), p)[0]
    import re
    proj = re.sub(r"[^A-Za-z0-9]", "-", p["run_dir"])
    spill = tmp_path / "cfg" / "projects" / proj / "some-id" / "tool-results" / "a.txt"
    assert decide(ev("Read", file_path=str(spill)), p)[0]
    other = tmp_path / "cfg" / "projects" / "other-project" / "S1" / "tool-results" / "a.txt"
    assert not decide(ev("Read", file_path=str(other)), p)[0]
    assert not decide(ev("Read", file_path=str(tmp_path / "cfg" / "projects" / proj / "x.jsonl")), p)[0]


def test_gate_t1_shell(tmp_path):
    p = _policy(tmp_path, "T1")
    ok = "lc-sandbox python out/scratch/fit.py --k=3 out/scratch/a.json"
    assert decide(ev("Bash", command=ok), p)[0]
    for bad in ["lc-sandbox python out/scratch/fit.py; cat /etc/passwd",
                "lc-sandbox python out/scratch/fit.py | tee x",
                "lc-sandbox python out/scratch/../../x.py",
                "lc-sandbox python bundle/x.py",
                "lc-sandbox python out/scratch/fit.py $(id)",
                "python3 out/scratch/fit.py",
                "cat out/predictions.json"]:
        assert not decide(ev("Bash", command=bad), p)[0], bad
    assert not decide({"tool_name": "Bash", "tool_input": {"command": ok, "run_in_background": True}}, p)[0]
    assert decide(ev("Write", file_path=f"{p['out']}/scratch/fit.py", content=""), p)[0]


def test_sibling_rule():
    a = {"run_id": "x-aaaaaa", "model": {"d": 1}, "schedule": {"total_steps": 10246}, "data": {"tokens_total": 1000000}}
    b = {"run_id": "y-bbbbbb", "model": {"d": 1}, "schedule": {"total_steps": 10243}, "data": {"tokens_total": 999700}}
    c = {"run_id": "z", "model": {"d": 2}, "schedule": {"total_steps": 10246}, "data": {"tokens_total": 1000000}}
    d = {"run_id": "w", "model": {"d": 1}, "schedule": {"total_steps": 20000}, "data": {"tokens_total": 2000000}}
    assert is_sibling(a, b)
    assert not is_sibling(a, c)
    assert not is_sibling(a, d)
    assert run_prefix("ncpl_marin_sweep-520m-10B-x-842d20") == "ncpl_marin_sweep-520m-10B-x"


def _session(tmp_path, preds):
    s = tmp_path / "sess"
    t = s / "run" / "bundle" / "targets" / "r00"
    t.mkdir(parents=True)
    (s / "run" / "out").mkdir()
    (t / "eval_steps.json").write_text("[0, 10, 20]")
    (s / "requests.json").write_text(json.dumps({"r00": "run_a"}))
    (s / "policy.json").write_text(json.dumps({"bundle": str(s / "run" / "bundle"), "out": str(s / "run" / "out")}))
    if preds is not None:
        (s / "run" / "out" / "predictions.json").write_text(json.dumps(preds))
    return s


def test_finalize_fail_closed(tmp_path):
    good = {"runs": [{"run_id": "r00", "predictions": {"0": 9.0, "10": 5.0, "20": 4.0}}]}
    s = _session(tmp_path / "a", good)
    assert finalize(s)["valid"]
    out = json.loads((s / "predictions_runid.json").read_text())
    assert out["runs"][0]["run_id"] == "run_a"
    for bad in [{"runs": [{"run_id": "r00", "predictions": {"0": 9.0, "10": 5.0}}]},
                {"runs": [{"run_id": "r00", "predictions": {"0": 9.0, "10": 5.0, "20": float("nan")}}]},
                {"runs": [{"run_id": "r00", "predictions": {"0": 9.0, "10": -1.0, "20": 4.0}}]},
                {"runs": []}, None]:
        s = _session(tmp_path / f"b{abs(hash(json.dumps(bad, default=str))) % 10**6}", bad)
        r = finalize(s)
        assert not r["valid"] and not (s / "predictions_runid.json").exists()


def test_lcbox_refuses_bad_args(tmp_path, capsys):
    p = _policy(tmp_path, "T1")
    sess = tmp_path
    p.update(venv=str(tmp_path / "venv"), caps={"cpu_seconds_total": 10, "cpu_seconds_per_call": 5,
                                                 "wall_seconds_per_call": 5, "memory_bytes": 2**30,
                                                 "threads": 1, "max_output_bytes": 1000})
    (sess / "policy.json").write_text(json.dumps(p))
    (sess / "logs").mkdir()
    (tmp_path / "run" / "out" / "scratch" / "ok.py").write_text("print(1)")
    for argv in [["python", "out/scratch/../x.py"], ["python", "bundle/x.py"], ["python", "out/scratch/missing.py"],
                 ["python", "out/scratch/ok.py", "$(id)"], ["bash", "out/scratch/ok.py"]]:
        with pytest.raises(SystemExit):
            lcbox.main(["--session", str(sess), *argv])
        assert "REFUSED" in capsys.readouterr().out


def _sandbox_python_ok() -> bool:
    import sys
    # the sandbox masks every top-level dir except system dirs, so the venv's interpreter must resolve under /usr
    return os.path.realpath(sys.executable).startswith(("/usr/", "/bin/")) and \
        os.system("unshare -r -n true >/dev/null 2>&1") == 0


@pytest.mark.skipif(not _sandbox_python_ok(),
                    reason="needs user namespaces and a venv whose python resolves under /usr (e.g. uv venv -p /usr/bin/python3)")
def test_local_sandbox_isolation(tmp_path, capsys):
    import sys
    p = _policy(tmp_path, "T1")
    p.update(venv=sys.prefix, sandbox_backend="local",
             caps={"cpu_seconds_total": 60, "cpu_seconds_per_call": 30, "wall_seconds_per_call": 60,
                   "memory_bytes": 4 * 2**30, "threads": 1, "max_output_bytes": 20000})
    (tmp_path / "policy.json").write_text(json.dumps(p))
    (tmp_path / "logs").mkdir()
    (tmp_path / "run" / "bundle" / "x.txt").write_text("x")
    (tmp_path / "run" / "out" / "scratch" / "probe.py").write_text(
        "import os, socket\n"
        "vis = sorted(d for d in os.listdir('/') if os.path.isdir('/' + d) and not os.path.islink('/' + d) and os.listdir('/' + d))\n"
        "print('VISIBLE', vis)\n"
        "print('HOME', os.path.exists(os.path.expanduser('~')) and os.path.expanduser('~') != '/mnt/run/out/scratch')\n"
        "try:\n    open('bundle/y.txt', 'w'); print('BUNDLE_RW')\nexcept OSError:\n    print('BUNDLE_RO')\n"
        "try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET_OPEN')\nexcept OSError:\n    print('NET_BLOCKED')\n"
        "open('out/scratch/ok.txt', 'w').write('1')\n")
    with pytest.raises(SystemExit) as e:
        sys.exit(lcbox.main(["--session", str(tmp_path), "python", "out/scratch/probe.py"]))
    out = capsys.readouterr().out
    assert e.value.code == 0, out
    vis = eval(out.split("VISIBLE ")[1].splitlines()[0])
    assert set(vis) <= {"bin", "sbin", "lib", "lib32", "lib64", "libx32", "etc", "proc", "dev", "sys", "usr", "mnt", "run"}
    assert "BUNDLE_RO" in out and "NET_BLOCKED" in out and "HOME False" in out
    assert (tmp_path / "run" / "out" / "scratch" / "ok.txt").exists()


def test_audit_stream_transcript(tmp_path):
    from losscast_bench.llmtrack.audit import audit
    p = _policy(tmp_path, "T0")
    p.update(session="S", caps={})
    (tmp_path / "policy.json").write_text(json.dumps(p))
    (tmp_path / "requests.json").write_text(json.dumps({"r00": "run_a"}))
    (tmp_path / "prompt.txt").write_text("LC-SESSION: S\nhello")
    (tmp_path / "logs").mkdir()
    read = {"file_path": f"{p['bundle']}/TASK.md"}
    (tmp_path / "logs" / "gate.jsonl").write_text(json.dumps(
        {"tool_use_id": "t1", "tool": "Read", "input": read, "allow": True, "session_id": "x"}) + "\n")

    def write(tools, uses):
        lines = [{"type": "system", "subtype": "init", "tools": tools, "mcp_servers": []},
                 {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 1, "output_tokens": 1},
                                                   "content": [{"type": "tool_use", "id": i, "name": n, "input": inp}
                                                               for i, n, inp in uses]}},
                 {"type": "result", "usage": {"input_tokens": 10, "output_tokens": 500,
                                              "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 90},
                  "total_cost_usd": 0.5}]
        t = tmp_path / "transcript.jsonl"
        t.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
        return audit(tmp_path, t)

    ok = write(["Read", "Write"], [("t1", "Read", read)])
    assert ok["verdict"] == "PASS", ok["problems"]
    assert ok["tokens"]["output"] == 500 and ok["tokens"]["total"] == 1600 and ok["cost_usd_list"] == 0.5
    bad = write(["Read", "Write", "Bash"], [("t1", "Read", read), ("t2", "Bash", {"command": "ls"})])
    assert bad["verdict"] == "FAIL"
    assert any("tools outside" in x for x in bad["problems"])
    assert any("without gate record" in x for x in bad["problems"])
