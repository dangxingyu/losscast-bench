"""Worker side of the Iris backend of lc-sandbox (runs inside an Iris CPU job; stdlib only).

The job directory holds bundle.tar.xz (the read-only bundle, built once per session), out.tar.xz
(the agent's current out/), job.json (script, args, caps) and this file. The worker:
  1. uses the task image's Python and scientific stack (`use_image_python`; the job then needs no
     network at all), or installs numpy/scipy/scikit-learn/pandas into a fresh venv;
  2. unpacks the run dir to /tmp/lcrun, makes bundle/ read-only;
  3. runs the agent's script once under rlimits (CPU, AS, FSIZE), a wall timeout, 4 threads, and a
     Python audit hook (sitecustomize) that blocks sockets/DNS, subprocesses, exec/fork/spawn,
     ctypes loading outside the venv/system libs, and writes outside out/;
  4. prints the script output between sentinels, then the changed files of out/ as a base64
     tar.xz between sentinels, then a JSON meta line (rc, cpu, peak RSS, guard events).
"""
from __future__ import annotations

import base64
import io
import json
import os
import resource
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUN = Path("/tmp/lcrun")
VENV = Path("/tmp/lcvenv")
GUARD = Path("/tmp/lcguard")

SITECUSTOMIZE = r'''
import sys, os
_RUN = "/tmp/lcrun"
_OUT = _RUN + "/out"
_VENV = "/tmp/lcvenv"
_LOG = _RUN + "/.guard_events"
_BLOCK = {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto",
          "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
          "pty.spawn", "os.startfile"}
def _note(msg):
    try:
        with open(_LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass
def _hook(event, args):
    if event in _BLOCK:
        _note("blocked " + event)
        raise PermissionError("[lc-sandbox] " + event + " is not allowed in T1")
    if event == "ctypes.dlopen":
        name = str(args[0]) if args and args[0] is not None else ""
        if not (args[0] is None or name.startswith(_VENV) or name.startswith(("/usr/lib", "/lib", "/usr/local/lib"))
                or name.startswith("lib")):
            _note("blocked ctypes.dlopen " + name)
            raise PermissionError("[lc-sandbox] ctypes.dlopen not allowed")
    if event == "open" and len(args) >= 2 and isinstance(args[0], (str, bytes)):
        mode = args[1] if isinstance(args[1], str) else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = any(c in mode for c in "wax+") or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        if writing:
            p = os.path.realpath(os.fsdecode(args[0]))
            if not (p.startswith(_OUT + "/") or p.startswith("/tmp/") and not p.startswith(_RUN + "/bundle")
                    or p.startswith("/dev/")):
                _note("blocked write " + p)
                raise PermissionError("[lc-sandbox] write outside out/ not allowed: " + p)
sys.addaudithook(_hook)
'''


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def snapshot(d: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns) for p in d.rglob("*") if p.is_file()}


def main() -> int:
    job = json.loads(Path("job.json").read_text())
    caps = job["caps"]
    t0 = time.time()
    if job.get("use_image_python"):
        # task image ships the scientific stack (no install, so the job needs no egress at all)
        py, libroot = sys.executable, sys.prefix
    else:
        r = sh(["uv", "venv", "-q", "-p", "python3", str(VENV)])
        r2 = sh(["uv", "pip", "install", "-q", "-p", str(VENV / "bin" / "python"), *job["packages"]])
        if r.returncode or r2.returncode:
            print("@@LCBOX-META " + json.dumps({"rc": -1, "error": "env setup failed",
                                                "stderr": (r.stderr + r2.stderr)[-2000:]}))
            return 0
        py, libroot = str(VENV / "bin" / "python"), str(VENV)
    setup_s = time.time() - t0
    import socket  # egress self-check from the (unguarded) worker: is the job's network really cut?
    try:
        socket.create_connection(("pypi.org", 443), timeout=3).close()
        egress = "open"
    except Exception as e:
        egress = f"blocked ({type(e).__name__})"
    RUN.mkdir(parents=True)
    with tarfile.open("bundle.tar.xz") as tf:
        tf.extractall(RUN, filter="data")
    with tarfile.open("out.tar.xz") as tf:
        tf.extractall(RUN, filter="data")
    for p in sorted((RUN / "bundle").rglob("*"), reverse=True):
        p.chmod(0o555 if p.is_dir() else 0o444)
    (RUN / "bundle").chmod(0o555)
    GUARD.mkdir()
    (GUARD / "sitecustomize.py").write_text(SITECUSTOMIZE.replace('_VENV = "/tmp/lcvenv"', f'_VENV = {libroot!r}'))
    before = snapshot(RUN / "out")

    t = str(caps["threads"])
    env = {"PATH": f"{Path(py).parent}:/usr/bin:/bin", "HOME": str(RUN / "out" / "scratch"), "LANG": "C.UTF-8",
           "PYTHONPATH": str(GUARD), "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": t,
           "OPENBLAS_NUM_THREADS": t, "MKL_NUM_THREADS": t, "NUMEXPR_NUM_THREADS": t, "PYTHONDONTWRITEBYTECODE": "1"}

    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (caps["cpu_seconds_per_call"], caps["cpu_seconds_per_call"] + 5))
        resource.setrlimit(resource.RLIMIT_AS, (caps["memory_bytes"], caps["memory_bytes"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024**2, 512 * 1024**2))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t1 = time.time()
    timed_out = False
    try:
        p = subprocess.run([py, "-s", job["script"], *job["args"]], cwd=RUN, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=limits,
                           timeout=caps["wall_seconds_per_call"])
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc, timed_out = e.stdout or b"", -9, True
    wall = time.time() - t1
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)

    text = out.decode("utf-8", "replace")
    mx = caps["max_output_bytes"]
    if len(text) > mx:
        text = text[: mx // 2] + f"\n[lc-sandbox] ... output truncated ({len(text)} chars) ...\n" + text[-mx // 2:]
    print("@@LCBOX-STDOUT-BEGIN")
    for line in text.splitlines():
        print("@@| " + line)
    print("@@LCBOX-STDOUT-END")

    after = snapshot(RUN / "out")
    changed = [k for k, v in after.items() if before.get(k) != v]
    deleted = [k for k in before if k not in after]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        for k in changed:
            tf.add(RUN / "out" / k, arcname=k)
    blob = base64.b64encode(buf.getvalue()).decode()
    too_big = len(blob) > job["max_return_b64"]
    if not too_big:
        for i in range(0, len(blob), 4000):
            print("@@LCBOX-OUT " + blob[i:i + 4000])
    guard = (RUN / ".guard_events").read_text().splitlines() if (RUN / ".guard_events").exists() else []
    print("@@LCBOX-META " + json.dumps({
        "rc": rc, "cpu_s": round(cpu, 3), "wall_s": round(wall, 3), "setup_s": round(setup_s, 1),
        "timed_out": timed_out, "peak_rss_kb": ru1.ru_maxrss, "changed": changed, "deleted": deleted,
        "return_too_big": too_big, "return_b64_bytes": len(blob), "guard_events": guard[:50],
        "host_cpus": os.cpu_count(), "egress_check": egress, "python": py}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
