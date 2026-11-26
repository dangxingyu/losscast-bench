"""T1 sandbox runner (LLM_TRACK section 3): ``lc-sandbox python FILE [ARGS]``.

Isolation (Linux, unprivileged; needs ``unshare`` and ``setpriv`` from util-linux and user namespaces):
  * new user, network, mount and pid namespaces: no network interface except a down loopback; own /proc;
  * filesystem: an empty tmpfs over every top-level directory except the system ones (/usr, /bin, /sbin, /lib*,
    /etc, /proc, /dev, /sys) plus any ``--hide`` path, then the bundle (read-only), the scratch dir (read-write)
    and the interpreter's prefixes (read-only) are bind-mounted back at their original paths; /dev/nvidia* are
    replaced by /dev/null;
  * all capabilities dropped (``setpriv``, bounding set cleared, ``noroot`` securebits) before user code runs,
    so the masks cannot be unmounted;
  * rlimits: RLIMIT_AS (default 8 GB), RLIMIT_CPU per call (600 s), RLIMIT_NPROC (64, counted per namespace),
    RLIMIT_FSIZE; a watchdog polls the process tree and kills it on wall time, total CPU or total RSS;
  * environment is rebuilt from scratch: CUDA_VISIBLE_DEVICES='', 4 threads for OMP/MKL/OpenBLAS/torch,
    PYTHONPATH = guard dir only (``sitecustomize`` guard, see guard/sitecustomize.py);
  * session CPU budget: a ledger in the log dir; calls are refused once the budget is spent.

Every call appends one JSON record to ``<log_dir>/calls.jsonl`` (argv, script sha256 + copy, limits, exit
status, CPU seconds, peak RSS, wall time, kill reason, stdout/stderr tails, guard events).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

GUARD_DIR = Path(__file__).resolve().parent / "guard"
# Allowlist: every top-level directory except these is masked with an empty tmpfs.
SYSTEM_TOPLEVEL = ("usr", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "etc", "proc", "dev", "sys")


def default_hide() -> list[str]:
    out = []
    for name in sorted(os.listdir("/")):
        p = os.path.join("/", name)
        if name in SYSTEM_TOPLEVEL or os.path.islink(p) or not os.path.isdir(p):
            continue
        out.append(p)
    return out


DEFAULT_HIDE = default_hide()
CLK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


@dataclass
class Limits:
    cpu_seconds_call: int = 600
    wall_seconds_call: int = 900
    mem_bytes: int = 8 << 30          # RLIMIT_AS per process
    rss_bytes_total: int = 12 << 30   # watchdog cap on the tree
    nproc: int = 64
    fsize_bytes: int = 2 << 30
    threads: int = 4
    session_cpu_seconds: float = 7200.0
    output_cap_bytes: int = 1 << 20


@dataclass
class SandboxSpec:
    bundle: list[str]                 # read-only roots (the guard also treats them as "bundle code")
    scratch: str                      # read-write working dir
    log_dir: str                      # outside the sandbox; never mounted inside
    python: str = sys.executable
    hide: list[str] = field(default_factory=lambda: list(DEFAULT_HIDE))
    extra_ro: list[str] = field(default_factory=list)
    limits: Limits = field(default_factory=Limits)
    fingerprint_lines: int = 5
    guard: bool = True                # T1 guard (sitecustomize); the model-track eval server runs without it
    # "ns": user/net/mount/pid namespaces + masks (needs unprivileged userns, e.g. the login/private machine).
    # "none": no namespaces; rlimits, watchdog, ledger, guard and logs only. Use ONLY where the platform already
    # isolates network and filesystem (Iris job with --egress-policy egress_policy_none --secret-behavior isolate,
    # or a pod without credentials); the call record says which mode ran.
    isolation: str = "ns"
    pythonpath: list[str] = field(default_factory=list)  # extra import roots (bound read-only)


# ── helpers ────────────────────────────────────────────────────────────────

def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _python_prefixes(python: str) -> list[str]:
    out = subprocess.run([python, "-c", "import sys,os;print('\\n'.join({sys.prefix,sys.base_prefix,"
                                        "os.path.dirname(os.path.realpath(sys.executable))}))"],
                         capture_output=True, text=True, check=True).stdout.split()
    res = set()
    for p in out + [os.path.dirname(os.path.realpath(python)), os.path.dirname(os.path.abspath(python))]:
        for rp in (os.path.abspath(p), os.path.realpath(p)):
            # bind the prefix root (…/bin's parent) so lib/ is visible too
            if os.path.basename(rp) == "bin":
                rp = os.path.dirname(rp)
            res.add(rp)
    # venv may live at a symlinked path; keep the unresolved one too
    vp = os.path.dirname(os.path.dirname(os.path.abspath(python)))
    res.add(vp)
    return sorted(res)


def build_fingerprints(bundle_roots: list[str], n: int = 5) -> dict:
    """Hashes of every window of n normalized non-blank lines of every model.py / optimizer.py in the bundle."""
    sys.path.insert(0, str(GUARD_DIR))
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_lc_guard_fp", GUARD_DIR / "fingerprint.py")
        fp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fp)
    finally:
        sys.path.pop(0)
    windows, files = set(), 0
    for root in bundle_roots:
        for p in Path(root).rglob("*.py"):
            if p.name not in ("model.py", "optimizer.py"):
                continue
            files += 1
            windows.update(fp.windows(fp.norm_lines(p.read_text(errors="replace")), n))
    return {"n": n, "files": files, "windows": sorted(windows)}


STAGE_CANDIDATES = ("/srv", "/media", "/var/opt", "/var/local", "/usr/local/src", "/boot")


def _stage_mountpoint(hide: list[str]) -> str:
    """A directory that is not under any *other* masked path (it is masked itself after staging)."""
    hidden = [os.path.realpath(h) for h in hide]
    for c in STAGE_CANDIDATES:
        if os.path.isdir(c) and not any(c.startswith(h.rstrip("/") + "/") for h in hidden):
            return c
    raise RuntimeError(f"no staging mountpoint available among {STAGE_CANDIDATES}")


def _covered(path: str, hidden: list[str]) -> bool:
    """True if ``path`` (as written or resolved) lies under a masked path."""
    for v in {os.path.abspath(path), os.path.realpath(path)}:
        if any(v == h or v.startswith(h.rstrip("/") + "/") for h in hidden):
            return True
    return False


def _hidden_paths(hide: list[str]) -> list[str]:
    """Mask both the literal and the resolved form of every path, plus the top-level dir of the resolved $HOME
    (home directories are often reached through chains of symlinks across network filesystems)."""
    out = set()
    home = os.path.expanduser("~")
    extra = []
    for h in (home, os.path.realpath(home)):
        parts = Path(h).parts
        if len(parts) > 1:
            extra.append(os.path.join("/", parts[1]))
    for h in list(hide) + extra:
        for v in (os.path.abspath(h), os.path.realpath(h)):
            if os.path.isdir(v) and v not in ("/", "/usr", "/bin", "/lib", "/lib64", "/etc", "/proc", "/dev", "/sys"):
                out.add(v)
    # drop children of masked parents (the parent mask already covers them)
    res = []
    for v in sorted(out, key=len):
        if not any(v.startswith(r.rstrip("/") + "/") for r in res):
            res.append(v)
    return res


def _prelude(spec: SandboxSpec, stage: str, binds: list[tuple[str, str, bool]], hidden: list[str]) -> str:
    """Shell script run as root inside the new namespaces: stage binds, mask, re-bind, drop caps, exec."""
    q = shlex.quote
    lines = ["set -eu",
             # staging area on a directory outside every masked path (its own tmpfs; removed before exec)
             f"mount -t tmpfs -o size=1m,mode=0700 lcstage {q(stage)}"]
    for i, (src, _dst, _ro) in enumerate(binds):
        lines.append(f"mkdir {q(stage)}/b{i}")
        lines.append(f"mount --rbind {q(src)} {q(stage)}/b{i}")
    for h in hidden:
        lines.append(f"[ -d {q(h)} ] && mount -t tmpfs -o size=4m,mode=0755 lcsbx {q(h)} || true")
    for i, (_src, dst, ro) in enumerate(binds):
        lines.append(f"mkdir -p {q(dst)}")
        lines.append(f"mount --rbind {q(stage)}/b{i} {q(dst)}")
        if ro:
            lines.append(f"mount -o remount,bind,ro,nosuid,nodev {q(dst)} 2>/dev/null || mount -o remount,bind,ro {q(dst)}")
    lines.append(f"umount -l {q(stage)}")
    lines.append(f"mount -t tmpfs -o size=4k,mode=0755 lcsbx {q(stage)}")
    lines.append("for d in /dev/nvidia* /dev/dri; do if [ -d \"$d\" ]; then mount -t tmpfs -o size=1k lcsbx \"$d\"; "
                 "elif [ -e \"$d\" ]; then mount --bind /dev/null \"$d\"; fi; done")
    lines.append("[ -d /proc/driver/nvidia ] && mount -t tmpfs -o size=1k lcsbx /proc/driver/nvidia || true")
    lim = spec.limits
    lines.append(f"ulimit -v {lim.mem_bytes // 1024} -t {lim.cpu_seconds_call} -u {lim.nproc} "
                 f"-f {lim.fsize_bytes // 512} -c 0")
    lines.append(f"cd {q(spec.scratch)}")
    lines.append('exec setpriv --no-new-privs --inh-caps=-all --ambient-caps=-all --bounding-set=-all '
                 '--securebits=+noroot,+noroot_locked,+no_setuid_fixup,+no_setuid_fixup_locked -- "$@"')
    return "\n".join(lines) + "\n"


def _tree(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo.extend(int(x) for x in f.read().split())
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return out


def _usage(pids: list[int]) -> tuple[float, int]:
    cpu, rss = 0.0, 0
    for p in pids:
        try:
            with open(f"/proc/{p}/stat") as f:
                st = f.read().rsplit(")", 1)[1].split()
            # fields after ')' : state(0) ... utime(11) stime(12) cutime(13) cstime(14) ... rss(21)
            cpu += (int(st[11]) + int(st[12]) + int(st[13]) + int(st[14])) / CLK
            rss += int(st[21]) * PAGE
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            pass
    return cpu, rss


def _ledger(log_dir: Path) -> dict:
    p = log_dir / "ledger.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"cpu_seconds": 0.0, "calls": 0, "refused": 0}


def _tail(p: Path, cap: int) -> str:
    if not p.exists():
        return ""
    b = p.read_bytes()
    return b[-min(cap, 65536):].decode("utf-8", "replace")


# ── main entry ──────────────────────────────────────────────────────────────

def run(spec: SandboxSpec, script: str, args: list[str] = (), *, label: str = "") -> dict:
    """Run ``python SCRIPT ARGS`` in the sandbox; returns (and logs) the call record."""
    lim = spec.limits
    log_dir = Path(spec.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(spec.scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    spec.scratch = str(scratch)
    bundle = [str(Path(b).resolve()) for b in spec.bundle]
    script_p = Path(script)
    if not script_p.is_absolute():
        script_p = scratch / script_p
    script_p = script_p.resolve()
    call_id = f"c{int(time.time() * 1000)}_{os.getpid()}"
    rec: dict = {"call_id": call_id, "label": label, "t_start": time.time(), "script": str(script_p),
                 "args": list(args), "limits": asdict(lim), "bundle": bundle, "scratch": str(scratch)}

    led = _ledger(log_dir)
    if led["cpu_seconds"] >= lim.session_cpu_seconds:
        led["refused"] += 1
        (log_dir / "ledger.json").write_text(json.dumps(led))
        rec.update(status="refused", reason="session CPU budget spent", exit_code=None)
        with open(log_dir / "calls.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
    if not (str(script_p).startswith(str(scratch) + "/")) or not script_p.exists():
        rec.update(status="refused", reason="script must be an existing file inside the scratch dir", exit_code=None)
        with open(log_dir / "calls.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
    # keep a copy of exactly what ran (for the post-hoc audit)
    (log_dir / "scripts").mkdir(exist_ok=True)
    rec["script_sha256"] = _sha256(script_p)
    shutil.copy2(script_p, log_dir / "scripts" / f"{call_id}_{script_p.name}")

    with tempfile.TemporaryDirectory(prefix="lcsbx-") as tmp:
        tmp = Path(tmp)
        stage = Path(_stage_mountpoint(spec.hide))
        # session-private guard dir: sitecustomize + boot + fingerprints, bind-mounted read-only
        gdir = tmp / "guard"
        shutil.copytree(GUARD_DIR, gdir, ignore=shutil.ignore_patterns("__pycache__"))
        fps = build_fingerprints(bundle, spec.fingerprint_lines)
        (gdir / "fingerprints.json").write_text(json.dumps(fps))
        guard_log = tmp / "guard_log.jsonl"
        guard_log.touch()
        rec["n_fingerprint_windows"] = len(fps["windows"])

        hidden = [h for h in _hidden_paths(spec.hide) if h != str(stage)]  # stage is masked last
        pyprefixes = _python_prefixes(spec.python)
        binds: list[tuple[str, str, bool]] = []
        for b in bundle:
            binds.append((b, b, True))
        binds.append((str(scratch), str(scratch), False))
        seen = set()
        for p in pyprefixes + list(spec.extra_ro) + list(spec.pythonpath):
            for v in (os.path.abspath(p), os.path.realpath(p)):
                if v not in seen and _covered(v, hidden) and os.path.isdir(v):
                    seen.add(v)
                    binds.append((v, v, True))
        binds.append((str(gdir), str(gdir), True))
        glog_dir = tmp / "glog"
        glog_dir.mkdir()
        shutil.move(str(guard_log), glog_dir / "guard_log.jsonl")
        guard_log = glog_dir / "guard_log.jsonl"
        binds.append((str(glog_dir), str(glog_dir), False))
        # refuse configurations that would expose the log dir
        if spec.isolation == "ns" and not _covered(str(log_dir), hidden):
            raise RuntimeError(f"log_dir {log_dir} must lie under a hidden path so the sandbox cannot see it")
        prelude = tmp / "prelude.sh"
        prelude.write_text(_prelude(spec, str(stage), binds, hidden))

        env = {
            "PATH": f"{os.path.dirname(os.path.abspath(spec.python))}:/usr/bin:/bin",
            "HOME": str(scratch), "TMPDIR": str(scratch), "LANG": "C.UTF-8",
            "PYTHONPATH": os.pathsep.join(([str(gdir)] if spec.guard else []) + list(spec.pythonpath)),
            "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "none",
            "OMP_NUM_THREADS": str(lim.threads), "MKL_NUM_THREADS": str(lim.threads),
            "OPENBLAS_NUM_THREADS": str(lim.threads), "NUMEXPR_NUM_THREADS": str(lim.threads),
            "LC_THREADS": str(lim.threads),
            "LC_GUARD_LOG": str(guard_log), "LC_GUARD_BUNDLE_ROOTS": os.pathsep.join(bundle),
            "LC_GUARD_FINGERPRINTS": str(gdir / "fingerprints.json"), "LC_GUARD_NLINES": str(spec.fingerprint_lines),
            "MPLBACKEND": "Agg",
        }
        pyargv = [spec.python, *([str(gdir / "lc_guard_boot.py")] if spec.guard else []), str(script_p), *args]
        if spec.isolation == "ns":
            cmd = ["unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "--mount-proc",
                   "--kill-child", "bash", str(prelude), *pyargv]
        elif spec.isolation == "none":
            if os.environ.get("LC_SANDBOX_PLATFORM_ISOLATED") != "1":
                raise RuntimeError("isolation='none' gives no network/filesystem isolation; it is only allowed inside a "
                                   "platform sandbox. Set LC_SANDBOX_PLATFORM_ISOLATED=1 there to confirm.")
            # no -u here: without a user namespace RLIMIT_NPROC counts every process of the user; the watchdog
            # enforces the process count instead
            cmd = ["bash", "-c", f"ulimit -v {lim.mem_bytes // 1024} -t {lim.cpu_seconds_call} "
                                 f"-f {lim.fsize_bytes // 512} -c 0; cd {shlex.quote(str(scratch))} && exec \"$@\"",
                   "lc-sandbox", *pyargv]
        else:
            raise ValueError(f"unknown isolation {spec.isolation!r}")
        rec["isolation"] = spec.isolation
        out_p, err_p = log_dir / f"{call_id}.stdout", log_dir / f"{call_id}.stderr"
        t0 = time.time()
        kill_reason = None
        peak_rss, cpu_seen = 0, 0.0
        with open(out_p, "wb") as fo, open(err_p, "wb") as fe:
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, env=env,
                                    start_new_session=True)
            while True:
                try:
                    pid_done, status, ru = os.wait4(proc.pid, os.WNOHANG)
                except ChildProcessError:
                    pid_done, status, ru = proc.pid, 0, None
                if pid_done:
                    break
                tree = _tree(proc.pid)
                cpu, rss = _usage(tree)
                cpu_seen = max(cpu_seen, cpu)
                peak_rss = max(peak_rss, rss)
                if time.time() - t0 > lim.wall_seconds_call:
                    kill_reason = "wall"
                elif led["cpu_seconds"] + cpu_seen > lim.session_cpu_seconds:
                    kill_reason = "session_cpu"
                elif cpu_seen > lim.cpu_seconds_call * max(1, lim.threads):
                    kill_reason = "call_cpu"
                elif rss > lim.rss_bytes_total:
                    kill_reason = "rss"
                elif len(tree) > lim.nproc + 4:
                    kill_reason = "nproc"
                elif fo.tell() > lim.output_cap_bytes * 4 or fe.tell() > lim.output_cap_bytes * 4:
                    kill_reason = "output"
                if kill_reason:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                time.sleep(0.2)
        wall = time.time() - t0
        cpu_final = (ru.ru_utime + ru.ru_stime) if ru else 0.0
        # ru covers the unshare process; its children's times are folded in via RUSAGE of waited children
        try:
            rc = os.waitstatus_to_exitcode(status)
        except ValueError:
            rc = None
        cpu_total = max(cpu_final, cpu_seen)
        try:
            cr = __import__("resource").getrusage(__import__("resource").RUSAGE_CHILDREN)
            rec["_rusage_children_cum"] = cr.ru_utime + cr.ru_stime
        except Exception:  # noqa: BLE001
            pass
        guard_events = [json.loads(ln) for ln in guard_log.read_text().splitlines() if ln.strip()]
        for p in (out_p, err_p):  # cap stored output
            if p.stat().st_size > lim.output_cap_bytes:
                with open(p, "r+b") as f:
                    f.truncate(lim.output_cap_bytes)
    led["cpu_seconds"] += cpu_total
    led["calls"] += 1
    (log_dir / "ledger.json").write_text(json.dumps(led))
    rec.update(status="killed" if kill_reason else ("ok" if rc == 0 else "error"), exit_code=rc,
               kill_reason=kill_reason, cpu_seconds=round(cpu_total, 3), peak_rss_bytes=peak_rss,
               wall_seconds=round(wall, 3), session_cpu_seconds=round(led["cpu_seconds"], 3),
               guard_events=guard_events, stdout_tail=_tail(out_p, lim.output_cap_bytes),
               stderr_tail=_tail(err_p, lim.output_cap_bytes))
    rec.pop("_rusage_children_cum", None)
    with open(log_dir / "calls.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="lc-sandbox", description="Run a Python script in the LossCast T1 sandbox.")
    ap.add_argument("--bundle", action="append", required=True, help="read-only bundle root (repeatable)")
    ap.add_argument("--scratch", required=True, help="writable working dir; the script must be inside it")
    ap.add_argument("--log-dir", required=True, help="where call records go (must be under a hidden path)")
    ap.add_argument("--python", default=os.environ.get("LC_SANDBOX_PYTHON", sys.executable))
    ap.add_argument("--cpu-seconds", type=int, default=600)
    ap.add_argument("--wall-seconds", type=int, default=900)
    ap.add_argument("--mem-gb", type=float, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--session-cpu-seconds", type=float, default=7200)
    ap.add_argument("--hide", action="append", default=None, help="extra paths to mask")
    ap.add_argument("--label", default="")
    ap.add_argument("--isolation", default="ns", choices=["ns", "none"],
                    help="'none' only inside a platform sandbox (Iris egress-none job, credential-free pod)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="python FILE [ARGS...]")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if len(cmd) < 2 or os.path.basename(cmd[0]) not in ("python", "python3"):
        ap.error("command must be: python FILE [ARGS...]")
    if any(c.startswith("-") for c in cmd[1:2]):
        ap.error("interpreter flags are not allowed; give a script file")
    lim = Limits(cpu_seconds_call=a.cpu_seconds, wall_seconds_call=a.wall_seconds, mem_bytes=int(a.mem_gb * (1 << 30)),
                 threads=a.threads, session_cpu_seconds=a.session_cpu_seconds)
    spec = SandboxSpec(bundle=a.bundle, scratch=a.scratch, log_dir=a.log_dir, python=a.python, limits=lim,
                       isolation=a.isolation)
    if a.hide:
        spec.hide += a.hide
    rec = run(spec, cmd[1], cmd[2:], label=a.label)
    sys.stdout.write(rec.get("stdout_tail", ""))
    sys.stderr.write(rec.get("stderr_tail", ""))
    if rec["status"] != "ok":
        msg = rec.get("reason") or rec.get("kill_reason") or f"exit {rec.get('exit_code')}"
        sys.stderr.write(f"\n[lc-sandbox] {rec['status']}: {msg}; cpu {rec.get('cpu_seconds')} s, "
                         f"session cpu {rec.get('session_cpu_seconds')} s\n")
        for ev in rec.get("guard_events", []):
            if ev.get("denied"):
                sys.stderr.write(f"[lc-sandbox] guard denied: {ev['event']}: {ev['detail'][:200]}\n")
    return 0 if rec["status"] == "ok" else (rec.get("exit_code") or 1)


if __name__ == "__main__":
    sys.exit(main())
