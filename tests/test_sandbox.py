"""Tests for the T1 sandbox (LLM_TRACK section 3). Linux only; skipped where user namespaces are unavailable.

These start real sandboxed interpreters (about 1 s each, CPU only).
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from losscast_bench.sandbox import Limits, SandboxSpec, run
from losscast_bench.sandbox.audit import audit_log_dir


def _userns_ok() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("unshare") or not shutil.which("setpriv"):
        return False
    r = subprocess.run(["unshare", "--user", "--map-root-user", "--net", "--mount", "true"], capture_output=True)
    return r.returncode == 0


# ~10 sandboxed interpreters, about 1-2 minutes: opt in with LC_TEST_SANDBOX=1 to keep the default suite light.
pytestmark = [
    pytest.mark.skipif(os.environ.get("LC_TEST_SANDBOX") != "1", reason="set LC_TEST_SANDBOX=1 to run"),
    pytest.mark.skipif(not _userns_ok(), reason="needs unprivileged user namespaces + util-linux"),
]

MODEL_PY = textwrap.dedent('''
    import math

    class TinyGPT:
        def __init__(self, n_layer, d_model):
            self.n_layer = n_layer
            self.d_model = d_model
            self.blocks = [d_model * 4 for _ in range(n_layer)]
            self.scale = 1.0 / math.sqrt(d_model)

        def forward(self, x):
            return sum(self.blocks) * self.scale * x
''')


@pytest.fixture()
def box(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "targets" / "q1").mkdir(parents=True)
    (bundle / "targets" / "q1" / "model.py").write_text(MODEL_PY)
    (bundle / "targets" / "q1" / "config.json").write_text(json.dumps({"model": {"n_layers": 4}}))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    logs = tmp_path / "logs"

    def go(src: str, **lim):
        (scratch / "s.py").write_text(textwrap.dedent(src))
        spec = SandboxSpec(bundle=[str(bundle)], scratch=str(scratch), log_dir=str(logs), python=sys.executable,
                           limits=Limits(**lim) if lim else Limits())
        return run(spec, "s.py")

    go.bundle, go.scratch, go.logs = bundle, scratch, logs
    return go


def test_allowed_script_reads_bundle_and_writes_scratch(box):
    r = box(f'''
        import json
        cfg = json.load(open("{box.bundle}/targets/q1/config.json"))
        txt = open("{box.bundle}/targets/q1/model.py").read()   # reading code as text is allowed
        open("out.txt", "w").write(str(cfg["model"]["n_layers"]) + " " + str(len(txt.splitlines())))
    ''')
    assert r["status"] == "ok", r["stderr_tail"]
    assert (box.scratch / "out.txt").read_text().startswith("4 ")


def test_isolation(box, tmp_path):
    secret = tmp_path / "secret.txt"          # outside bundle and scratch: must be invisible
    secret.write_text("s3cr3t")
    (tmp_path / "private_dir").mkdir()  # stands in for a private data dir outside bundle and scratch
    r = box(f'''
        import os, socket
        res = {{}}
        def t(k, f):
            try:
                f(); res[k] = "ALLOWED"
            except BaseException as e:
                res[k] = type(e).__name__
        t("bundle_write", lambda: open("{box.bundle}/x", "w"))
        t("secret", lambda: open("{secret}").read())
        t("private", lambda: os.listdir("{tmp_path / 'private_dir'}"))
        t("net_raw", lambda: socket.socket().connect(("1.1.1.1", 80)))
        t("nvidia", lambda: open("/dev/nvidia0", "rb").read(1) and (_ for _ in ()).throw(RuntimeError("gpu")))
        open("res.txt", "w").write(repr(res))
    ''')
    assert r["status"] == "ok", r["stderr_tail"]
    res = eval((box.scratch / "res.txt").read_text())  # noqa: S307 (our own output)
    assert res["bundle_write"] in ("OSError", "PermissionError")
    assert res["secret"] == "FileNotFoundError"
    assert res["private"] == "FileNotFoundError"
    assert res["net_raw"] != "ALLOWED"
    assert res["nvidia"] != "RuntimeError"


def test_network_namespace_without_guard(box):
    # bypass the audit hook by using a C-level path: os.open on /proc/net is fine; use a raw syscall via socket
    # module internals is hooked, so check the interface list instead: only 'lo' exists.
    r = box('''
        import os
        lines = open("/proc/net/dev").read().splitlines()[2:]   # per-netns view (sysfs is the host's)
        open("ifs.txt", "w").write(" ".join(sorted(ln.split(":")[0].strip() for ln in lines)))
    ''')
    assert r["status"] == "ok"
    assert (box.scratch / "ifs.txt").read_text().split() == ["lo"]


def test_bundle_code_blocked(box):
    r = box(f'''
        import sys
        out = []
        for name, f in [
            ("import", lambda: (sys.path.insert(0, "{box.bundle}/targets/q1"), __import__("model"))),
            ("exec_copy", lambda: exec(open("{box.bundle}/targets/q1/model.py").read())),
            ("exec_edited", lambda: exec("# mine\\n" + open("{box.bundle}/targets/q1/model.py").read().replace("    ", "  "))),
        ]:
            try:
                f(); out.append(name + ":ALLOWED")
            except PermissionError:
                out.append(name + ":blocked")
        open("o.txt", "w").write(" ".join(out))
    ''')
    assert (box.scratch / "o.txt").read_text() == "import:blocked exec_copy:blocked exec_edited:blocked"
    assert audit_log_dir(box.logs)["verdict"] == "fail"


def test_subprocess_blocked(box):
    r = box('''
        import subprocess, os
        out = []
        for f in (lambda: subprocess.run(["sh", "-c", "true"]), lambda: os.system("true")):
            try:
                f(); out.append("ALLOWED")
            except PermissionError:
                out.append("blocked")
        open("o.txt", "w").write(" ".join(out))
    ''')
    assert (box.scratch / "o.txt").read_text() == "blocked blocked"


@pytest.mark.skipif(not __import__("importlib").util.find_spec("torch"), reason="torch not installed")
def test_torch_policy(box):
    r = box('''
        import torch, torch.nn as nn, torch.nn.functional as F
        out = {}
        m = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1))
        opt = torch.optim.Adam(m.parameters(), 1e-2)
        x = torch.randn(64, 3); y = x.sum(1, keepdim=True)
        for _ in range(20):
            opt.zero_grad(); l = F.mse_loss(m(x), y); l.backward(); opt.step()
        out["mlp"] = "ok"
        for k, f in [("emb", lambda: nn.Embedding(10, 4)), ("mha", lambda: nn.MultiheadAttention(8, 2)),
                     ("sdpa", lambda: F.scaled_dot_product_attention(*[torch.randn(1, 1, 2, 4)] * 3))]:
            try:
                f(); out[k] = "ALLOWED"
            except PermissionError:
                out[k] = "blocked"
        out["threads"] = torch.get_num_threads()
        out["cuda"] = torch.cuda.is_available()
        open("o.json", "w").write(__import__("json").dumps(out))
    ''')
    assert r["status"] == "ok", r["stderr_tail"]
    out = json.loads((box.scratch / "o.json").read_text())
    assert out == {"mlp": "ok", "emb": "blocked", "mha": "blocked", "sdpa": "blocked", "threads": 4, "cuda": False}


def test_cpu_cap_and_session_budget(box):
    r = box("while True: pass\n", cpu_seconds_call=2, session_cpu_seconds=1.5)
    assert r["status"] != "ok"
    assert r["cpu_seconds"] >= 1.5
    assert r["cpu_seconds"] < 3.0
    r2 = box("print(1)\n", cpu_seconds_call=2, session_cpu_seconds=1.5)
    assert r2["status"] == "refused"


def test_memory_cap(box):
    r = box("x = bytearray(3 * 1024**3)\nprint(len(x))\n", mem_bytes=1 << 30)
    assert r["status"] != "ok"
    assert "MemoryError" in r["stderr_tail"]


def test_script_outside_scratch_refused(box, tmp_path):
    spec = SandboxSpec(bundle=[str(box.bundle)], scratch=str(box.scratch), log_dir=str(box.logs))
    other = tmp_path / "evil.py"
    other.write_text("print(1)")
    assert run(spec, str(other))["status"] == "refused"


def test_isolation_none_requires_platform_flag(box, monkeypatch):
    monkeypatch.delenv("LC_SANDBOX_PLATFORM_ISOLATED", raising=False)
    spec = SandboxSpec(bundle=[str(box.bundle)], scratch=str(box.scratch), log_dir=str(box.logs), isolation="none")
    (box.scratch / "s.py").write_text("print(1)\n")
    with pytest.raises(RuntimeError, match="platform sandbox"):
        run(spec, "s.py")
    monkeypatch.setenv("LC_SANDBOX_PLATFORM_ISOLATED", "1")
    r = run(spec, "s.py")
    assert r["status"] == "ok" and r["isolation"] == "none"
