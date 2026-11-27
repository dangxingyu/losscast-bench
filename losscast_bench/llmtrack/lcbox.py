"""lc-sandbox (local backend): the T1 sandbox launcher (stdlib only; `python3 -I lcbox.py`).

    lc-sandbox python out/scratch/<script>.py [args...]
    (= python3 -I lcbox.py --session <session_dir> python out/scratch/<script>.py [args...])

Runs one Python script from the session's `out/scratch/` directory inside a fresh
user + mount + network + pid namespace (util-linux `unshare`, no root needed):

  * filesystem: the agent's run directory is the only project data visible, at
    /mnt/run (cwd; `bundle/` read-only, `out/` writable); the Python venv is mounted
    read-only at /mnt/venv; /scr, /afs, /home, /root, /tmp, /var/tmp, /dev/shm,
    /run, /media, /srv are replaced by empty tmpfs (so the repo, ground truth,
    private/, credentials and other users' files are not reachable);
  * network: new empty netns (loopback down) -> no network;
  * processes: new pid namespace with its own /proc;
  * caps: RLIMIT_CPU per call, RLIMIT_AS, RLIMIT_FSIZE, wall-clock timeout,
    thread env vars, and a cumulative CPU-seconds budget per session;
  * logging: every call is appended to <session>/logs/lcbox_ledger.jsonl and a
    snapshot of all `out/scratch/**/*.py` is archived to <session>/logs/scripts/<n>/.

There is no GPU on the hosts we run this on, CUDA_VISIBLE_DEVICES is emptied,
and the venv contains no torch/jax (T1 may not train proxies of the target).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HIDE = ["/scr", "/afs", "/home", "/root", "/tmp", "/var/tmp", "/dev/shm", "/run", "/media", "/srv"]
ARG_RE = re.compile(r"^[A-Za-z0-9_./=:,+-]{1,200}$")

INNER = r"""
set -e
R="$1"; V="$2"; shift 2
mount -t tmpfs -o size=16m tmpfs /mnt
mkdir -p /mnt/run /mnt/venv
mount --bind "$R" /mnt/run
mount -o remount,ro,bind /mnt/run
mount --bind "$R/out" /mnt/run/out
mount --bind "$V" /mnt/venv
mount -o remount,ro,bind /mnt/venv
# allowlist: mask EVERY top-level directory except system dirs (home is reachable through several
# top-level mounts on shared hosts, so a blacklist is not enough); fail closed.
for d in /*; do
  case "$d" in /usr|/bin|/sbin|/lib|/lib32|/lib64|/libx32|/etc|/proc|/dev|/sys|/mnt) continue;; esac
  if [ -d "$d" ] && [ ! -L "$d" ]; then
    mount -t tmpfs -o size=512m,mode=755 tmpfs "$d" 2>/dev/null || { echo "[lc-sandbox] cannot mask $d" >&2; exit 97; }
  fi
done
mount -t tmpfs -o size=64m tmpfs /dev/shm 2>/dev/null || { echo "[lc-sandbox] cannot mask /dev/shm" >&2; exit 97; }
cd /mnt/run
exec "$@"
"""


def die(msg: str, code: int = 2) -> None:
    print(f"[lcbox] REFUSED: {msg}")
    sys.exit(code)


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] != "--session" or argv[2] != "python":
        die("usage: lc-sandbox python out/scratch/<script>.py [args...]")
    session = Path(argv[1]).resolve()
    pol = json.loads((session / "policy.json").read_text())
    if pol.get("tier") != "T1":
        die("session tier does not allow execution")
    run = Path(pol["run_dir"]).resolve()
    venv = Path(pol["venv"]).resolve()
    caps = pol["caps"]
    script, args = argv[3], argv[4:]
    scratch = run / "out" / "scratch"

    # Script must be a .py file under out/scratch/, given as a plain relative path.
    if not ARG_RE.match(script) or ".." in script.split("/") or not script.startswith("out/scratch/") \
            or not script.endswith(".py"):
        die(f"script must be out/scratch/<name>.py, got {script!r}")
    sp = (run / script).resolve()
    if not str(sp).startswith(str(scratch) + "/") or not sp.is_file():
        die(f"script not found under out/scratch/: {script}")
    for a in args:
        if not ARG_RE.match(a) or ".." in a.split("/"):
            die(f"argument not allowed: {a!r}")

    logs = session / "logs"
    ledger = logs / "lcbox_ledger.jsonl"
    used = 0.0
    n = 0
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                used += rec.get("cpu_s", 0.0)
                if rec.get("event", "start") == "start":
                    n += 1
    budget = caps["cpu_seconds_total"]
    if used >= budget:
        die(f"session CPU budget exhausted ({used:.0f}/{budget} CPU-s)")
    per_call = int(min(caps["cpu_seconds_per_call"], max(1, budget - used)))

    # Archive the code that is about to run.
    snap = logs / "scripts" / f"{n:03d}"
    snap.mkdir(parents=True, exist_ok=True)
    for p in scratch.rglob("*.py"):
        rel = p.relative_to(scratch)
        (snap / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, snap / rel)
    sha = hashlib.sha256(sp.read_bytes()).hexdigest()[:12]

    backend = pol.get("sandbox_backend", "local")
    with open(ledger, "a") as f:
        f.write(json.dumps({"n": n, "event": "start", "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            "script": script, "args": args, "sha": sha, "backend": backend}) + "\n")
    if backend == "iris":
        text, rc, cpu, wall, timed_out, extra = run_iris(session, pol, run, script, args, per_call, n)
    else:
        text, rc, cpu, wall, timed_out, extra = run_local(pol, run, venv, script, args, per_call)

    mx = caps["max_output_bytes"]
    truncated = len(text) > mx
    if truncated:
        text = text[: mx // 2] + f"\n[lc-sandbox] ... output truncated ({len(text)} chars) ...\n" + text[-mx // 2:]
    rec = {"n": n, "event": "end", "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "script": script, "args": args,
           "sha": sha, "backend": backend, "rc": rc, "cpu_s": round(cpu, 3), "wall_s": round(wall, 3),
           "timed_out": timed_out, "out_chars": len(text), "truncated": truncated, **extra}
    with open(ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    (logs / "calls").mkdir(exist_ok=True)
    (logs / "calls" / f"{n:03d}.txt").write_text(text)
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    print(f"[lc-sandbox] rc={rc} cpu={cpu:.1f}s wall={wall:.1f}s"
          f"{' TIMEOUT' if timed_out else ''} budget_left={budget - used - cpu:.0f} CPU-s")
    return 0 if rc == 0 else 1


def run_local(pol, run, venv, script, args, per_call):
    caps = pol["caps"]
    real_py = os.path.realpath(venv / "bin" / "python")
    if not real_py.startswith(("/usr/", "/bin/")):
        return (f"[lc-sandbox] sandbox venv python resolves to {real_py}, which the sandbox masks; build the venv "
                "from a system python (uv venv -p /usr/bin/python3). Infrastructure error, not counted.\n",
                -1, 0.0, 0.0, False, {"infra_error": "venv python outside system dirs"})
    t = str(caps["threads"])
    env_cmd = [
        "/usr/bin/env", "-i", "PATH=/mnt/venv/bin:/usr/bin:/bin", "HOME=/mnt/run/out/scratch",
        "LANG=C.UTF-8", "MPLBACKEND=Agg", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=" + t,
        "OPENBLAS_NUM_THREADS=" + t, "MKL_NUM_THREADS=" + t, "NUMEXPR_NUM_THREADS=" + t,
        "PYTHONDONTWRITEBYTECODE=1",
        "/usr/bin/prlimit", f"--cpu={per_call}", f"--as={caps['memory_bytes']}",
        f"--fsize={512 * 1024**2}", "--core=0", "--",
        "/mnt/venv/bin/python", "-E", "-s", script, *args,
    ]
    inner = INNER
    cmd = ["/usr/bin/unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork",
           "--mount-proc", "--", "/bin/sh", "-c", inner, "lcbox", str(run), str(venv), *env_cmd]
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=caps["wall_seconds_per_call"])
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return out.decode("utf-8", "replace"), proc.returncode, cpu, wall, timed_out, {}


# Iris backend configuration comes from the environment (no site defaults in the public repo):
#   LOSSCAST_IRIS_CLI (path of the iris CLI), LOSSCAST_IRIS_CLUSTER (cluster name),
#   LOSSCAST_IRIS_PYTHONPATH (optional, extra PYTHONPATH for the CLI),
#   LOSSCAST_IRIS_TASK_IMAGE (optional: a task image with numpy/scipy/scikit-learn/pandas preinstalled, e.g. a
#   public Jupyter scipy-notebook image; then the worker installs nothing and the job runs with no egress at all).
PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas"]
EGRESS = os.environ.get("LCBOX_EGRESS", "egress_policy_none")


def _tar_xz(src_dir: Path, arc_root: str, dst: Path) -> None:
    import tarfile
    with tarfile.open(dst, "w:xz") as tf:
        tf.add(src_dir, arcname=arc_root)


def run_iris(session, pol, run, script, args, per_call, n):
    """Ship the call to an Iris CPU job (batch priority, isolated secrets) and apply returned out/ files."""
    import base64
    import io
    import tarfile
    caps = pol["caps"]
    iris_cli, cluster = os.environ.get("LOSSCAST_IRIS_CLI"), os.environ.get("LOSSCAST_IRIS_CLUSTER")
    if not iris_cli or not cluster:
        return ("[lc-sandbox] Iris backend needs LOSSCAST_IRIS_CLI and LOSSCAST_IRIS_CLUSTER (infrastructure error, "
                "not counted)\n", -1, 0.0, 0.0, False, {"infra_error": "iris not configured"})
    logs = session / "logs"
    bundle_tar = logs / "bundle.tar.xz"
    if not bundle_tar.exists():
        tmp = logs / "bundle.tar.xz.tmp"
        _tar_xz(run / "bundle", "bundle", tmp)
        tmp.rename(bundle_tar)
    jd = Path("/tmp") / f"lcsbx-{session.name}-{n:03d}-{os.getpid()}"
    jd.mkdir(parents=True)
    shutil.copyfile(bundle_tar, jd / "bundle.tar.xz")
    _tar_xz(run / "out", "out", jd / "out.tar.xz")
    shutil.copyfile(Path(__file__).parent / "sandbox_worker.py", jd / "sandbox_worker.py")
    wcaps = dict(caps, cpu_seconds_per_call=per_call)
    image = pol.get("iris_task_image") or os.environ.get("LOSSCAST_IRIS_TASK_IMAGE")
    (jd / "job.json").write_text(json.dumps({"script": script, "args": args, "caps": wcaps,
                                             "packages": PACKAGES, "use_image_python": bool(image),
                                             "max_return_b64": 8_000_000}))
    name = f"losscast-llmtrack-{session.name}-{n:03d}-{int(time.time())}".lower()
    cmd = [iris_cli, "--cluster", cluster, "job", "run", "--no-sync", "--priority", "batch",
           "--secret-behavior", "isolate", "--enable-extra-resources", "--egress-policy", EGRESS, "--cpu", str(caps["threads"]),
           "--memory", f"{caps['memory_bytes'] // 1024**3 + 2}GB", "--disk", "10GB",
           "--timeout", str(caps["wall_seconds_per_call"] + 300), "--job-name", name,
           *(["--task-image", image] if image else []),
           "--", "python3", "sandbox_worker.py"]
    env = dict(os.environ)
    if os.environ.get("LOSSCAST_IRIS_PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["LOSSCAST_IRIS_PYTHONPATH"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=jd, env=env, capture_output=True, text=True,
                           timeout=caps["wall_seconds_per_call"] + 420)
        log = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else ""
    wall_total = time.time() - t0
    (logs / "calls").mkdir(exist_ok=True)
    (logs / "calls" / f"{n:03d}.iris.log").write_text(log[-200000:])
    body, blob, meta = [], [], None
    for line in log.splitlines():
        if " | " not in line or "task=" not in line:
            continue
        c = line.split(" | ", 1)[1]
        if c.startswith("@@| "):
            body.append(c[4:])
        elif c.startswith("@@LCBOX-OUT "):
            blob.append(c[len("@@LCBOX-OUT "):])
        elif c.startswith("@@LCBOX-META "):
            meta = json.loads(c[len("@@LCBOX-META "):])
    shutil.rmtree(jd, ignore_errors=True)
    if meta is None:
        tail = "\n".join(log.splitlines()[-15:])
        return (f"[lc-sandbox] Iris job {name} returned no result (infrastructure failure, not counted).\n{tail}",
                -1, 0.0, wall_total, False, {"iris_job": name})
    if "cpu_s" not in meta:  # worker-side setup failure (e.g. packages not installable without egress)
        return (f"[lc-sandbox] Iris job {name}: sandbox setup failed (infrastructure failure, not counted): "
                f"{meta.get('error')}\n{str(meta.get('stderr', ''))[-600:]}", -1, 0.0, wall_total, False,
                {"iris_job": name, "infra_error": meta.get("error")})
    applied = []
    if blob and not meta.get("return_too_big"):
        out_dir = (run / "out").resolve()
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(blob))), mode="r:xz") as tf:
            for m in tf.getmembers():
                dst = (out_dir / m.name).resolve()
                if not m.isfile() or not str(dst).startswith(str(out_dir) + "/"):
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(tf.extractfile(m).read())
                applied.append(m.name)
    for k in meta.get("deleted", []):
        dst = (run / "out" / k).resolve()
        if str(dst).startswith(str((run / "out").resolve()) + "/") and dst.is_file():
            dst.unlink()
    text = "\n".join(body) + "\n"
    if meta.get("return_too_big"):
        text += "[lc-sandbox] files written to out/ were too large to return (>6 MB compressed) and were dropped\n"
    if meta.get("guard_events"):
        text += "[lc-sandbox] guard events: " + "; ".join(meta["guard_events"][:5]) + "\n"
    extra = {"iris_job": name, "wall_total_s": round(wall_total, 1), "setup_s": meta.get("setup_s"),
             "peak_rss_kb": meta.get("peak_rss_kb"), "files_returned": applied,
             "guard_events": meta.get("guard_events", []), "egress_check": meta.get("egress_check")}
    return text, meta["rc"], meta["cpu_s"], meta["wall_s"], meta["timed_out"], extra


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
