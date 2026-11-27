#!/usr/bin/env python
"""Submit / inspect / collect LossCast TPU runs on the Marin Iris cluster (jobs named losscast-tpu-*).

    python lc_submit.py submit SPEC.json [SPEC.json ...]   # one Iris job per spec (TPU from spec["tpu"])
    python lc_submit.py status                            # our losscast-tpu-* jobs
    python lc_submit.py logs RUN_ID [N]                   # tail of the job log
    python lc_submit.py collect RUN_ID                    # parse LOSSCAST_EVAL lines -> runs/<run_id>.curve.json
    python lc_submit.py cancel RUN_ID                     # only ever our own losscast-tpu-* job

Runs on the login node: light CPU only. No credential file is read; jobs use --secret-behavior isolate so no
credential bundle is forwarded to pods. The job writes only under $LOSSCAST_GCS_ROOT.

Required environment (no internal defaults; keep them in a git-ignored local env file):
  LOSSCAST_WORKSPACE      local dir for bundles/ and state/
  LOSSCAST_MARIN_CHECKOUT git checkout of marin-community/marin to bundle (its HEAD is recorded per run)
  IRIS_BIN                path to the `iris` CLI;  IRIS_PYTHONPATH  PYTHONPATH it needs (may be empty)
  IRIS_USER_PREFIX        the controller's job-id prefix for your user, e.g. "/<user>/"
  LOSSCAST_GCS_ROOT       store prefix for checkpoints and curves (forwarded to the job)
  LOSSCAST_DATA_BUCKET    bucket holding Marin's tokenized caches, same region as the TPUs (forwarded)
  LOSSCAST_TPU_REGION     region to schedule in (the caches' region)
Optional:
  LOSSCAST_REGIONS        JSON {region: {"data": bucket, "root": store prefix}} for multi-region fleets; a spec with
                          "region" uses that region's data bucket and store prefix (data and checkpoints stay in-region)
  LOSSCAST_MAX_LIVE       cap on live losscast-tpu jobs (default 8)
  LOSSCAST_SUBSET_PREFIX  bucket-relative prefix of the copied data subset (data mix "nemotron_sub")
  LOSSCAST_STORE_PREFIX   bucket-relative store prefix used when a job resolves its bucket itself (region "any")
Spec fields used here: tpu (one type or a comma list of same-host-count types), region, preemptible (bool),
cpu, memory, disk, timeout_s, max_retries.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def need(name: str, allow_empty: bool = False) -> str:
    v = os.environ.get(name)
    if v is None or (not v and not allow_empty):
        sys.exit(f"set {name} (see module docstring)")
    return v


BASE = Path(need("LOSSCAST_WORKSPACE"))
MARIN = Path(need("LOSSCAST_MARIN_CHECKOUT"))
BUNDLES = BASE / "bundles"
STATE = BASE / "state"
IRIS = need("IRIS_BIN")
BELAY = need("IRIS_PYTHONPATH", allow_empty=True)
USER = need("IRIS_USER_PREFIX")
PREFIX = "losscast-tpu-"
MAX_LIVE = int(os.environ.get("LOSSCAST_MAX_LIVE", "8"))
REGIONS = json.loads(os.environ.get("LOSSCAST_REGIONS") or "{}")
LIVE = ("pending", "running", "building", "assigned")


def iris(*args, timeout=300):
    return subprocess.run([IRIS, "--cluster", "marin", *args], env={**os.environ, "PYTHONPATH": BELAY}, cwd="/tmp",
                          capture_output=True, text=True, timeout=timeout)


def git(*args, cwd=MARIN):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def fleet_hash() -> str:
    h = hashlib.sha256()
    for f in ("lc_train.py",):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:10]


def make_bundle() -> tuple[Path, str, str]:
    commit, fh = git("rev-parse", "HEAD"), fleet_hash()
    bundle = BUNDLES / f"marin-{commit[:8]}-fleet-{fh}"
    if not (bundle / "losscast_tpu/lc_train.py").exists():
        tmp = bundle.with_suffix(".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        for rel in filter(None, git("ls-files", "-z").split("\0")):
            src = MARIN / rel
            if src.is_file() and not src.is_symlink():
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, tmp / rel)
            elif src.is_symlink():
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.readlink(src), tmp / rel)
        (tmp / "losscast_tpu").mkdir()
        (tmp / "losscast_tpu/__init__.py").write_text("")
        shutil.copy2(HERE / "lc_train.py", tmp / "losscast_tpu/lc_train.py")
        (tmp / "LOSSCAST_BUNDLE").write_text(f"marin {commit}\nfleet {fh}\n")
        tmp.rename(bundle)
    for helper in ("fetch_curves.py",):  # CPU helpers (not training code; not part of the fleet hash)
        if (HERE / helper).exists() and not (bundle / "losscast_tpu" / helper).exists():
            shutil.copy2(HERE / helper, bundle / "losscast_tpu" / helper)
    return bundle, commit, fh


def our_jobs(prefix: str = PREFIX) -> list[tuple[str, str, str]]:
    out = iris("job", "list", "--prefix", USER + prefix, "--limit", "5000").stdout
    rows = []
    for line in out.splitlines():
        if line.startswith(USER + prefix):
            parts = line.split(None, 3)
            rows.append((parts[0].removeprefix(USER), parts[1].lower(), parts[3] if len(parts) > 3 else ""))
    return rows


def region_env(spec: dict) -> tuple[str, str, str]:
    """(region, data bucket, store prefix) for a spec: its own region if set, else the default env."""
    region = spec.get("region") or need("LOSSCAST_TPU_REGION")
    if region == "any":  # Iris places it in any of spec["regions"]; the job resolves its in-region bucket at start
        return region, "auto", "auto"
    if region in REGIONS:
        return region, REGIONS[region]["data"], REGIONS[region]["root"]
    if region != need("LOSSCAST_TPU_REGION"):
        sys.exit(f"region {region} not in LOSSCAST_REGIONS")
    return region, need("LOSSCAST_DATA_BUCKET"), need("LOSSCAST_GCS_ROOT")


def submit(spec_path: str, dry: bool = False, suffix: str = "", live: list | None = None) -> int:
    spec = json.loads(Path(spec_path).read_text())
    run_id = spec["run_id"]
    assert all(c.isalnum() or c in "-_." for c in run_id), run_id
    name = PREFIX + run_id + (f"-{suffix}" if suffix else "")
    if live is None:
        live = [r for r in our_jobs() if r[1] in LIVE]
    if any(r[0] == name for r in live):
        print(f"skip {name}: already live")
        return -1
    if len(live) >= MAX_LIVE and not dry:
        sys.exit(f"{len(live)} live losscast-tpu jobs >= {MAX_LIVE}; not submitting {name}")
    region, data_bucket, root = region_env(spec)
    bundle, commit, fh = make_bundle()
    argv = [IRIS, "--cluster", "marin", "job", "run", "--no-wait", "--job-name", name, "--enable-extra-resources",
            "--tpu", spec["tpu"], *[a for r in (spec["regions"] if region == "any" else [region]) for a in ("--region", r)], "--cpu", str(spec.get("cpu", 8)), "--memory",
            spec.get("memory", "96GB"), "--disk", spec.get("disk", "50GB"), "--priority", "batch",
            "--timeout", str(int(spec.get("timeout_s", 6 * 3600))), "--max-retries", str(spec.get("max_retries", 0)),
            "--secret-behavior", "isolate", "--sync-package", "marin-levanter", "--extra", "tpu",
            "-e", "LC_SPEC", json.dumps(spec, separators=(",", ":")), "-e", "LC_MARIN_COMMIT", commit,
            "-e", "LC_FLEET_COMMIT", fh, "-e", "LOSSCAST_GCS_ROOT", root,
            "-e", "LOSSCAST_DATA_BUCKET", data_bucket,
            "-e", "LOSSCAST_SUBSET_PREFIX", os.environ.get("LOSSCAST_SUBSET_PREFIX", ""),
            "-e", "LOSSCAST_STORE_PREFIX", os.environ.get("LOSSCAST_STORE_PREFIX", ""),
            "-e", "LOSSCAST_REGION_BUCKETS", json.dumps({r: v["data"] for r, v in REGIONS.items()}), "-e", "PYTHONUNBUFFERED", "1", "-e", "WANDB_MODE", "disabled",
            "-e", "JAX_PLATFORMS", "tpu,cpu", "--", "python", "-m", "losscast_tpu.lc_train"]
    if spec.get("preemptible") is not None:
        argv[argv.index("--priority"):argv.index("--priority")] = ["--preemptible" if spec["preemptible"] else "--no-preemptible"]
    if dry:
        print(" ".join(a if len(a) < 200 else a[:60] + "..." for a in argv[:-4]))
        return 0
    done = subprocess.run(argv, cwd=bundle, env={**os.environ, "PYTHONPATH": BELAY}, capture_output=True, text=True,
                          timeout=600)
    tail = "\n".join(l for l in (done.stdout + done.stderr).splitlines() if not l.startswith("I2026"))[-1500:]
    print(f"submit {name} rc={done.returncode} bundle={bundle.name}\n{tail}")
    STATE.mkdir(exist_ok=True)
    with open(STATE / "submissions.jsonl", "a") as f:
        f.write(json.dumps({"run_id": run_id, "job": name, "rc": done.returncode, "marin": commit, "fleet": fh,
                            "spec": spec_path, "tpu": spec["tpu"], "region": region,
                            "preemptible": spec.get("preemptible"), "time": __import__("time").time()}) + "\n")
    return done.returncode


def job_name(run_id: str) -> str:
    """Latest job submitted for run_id (run_id may also be given as a full job suffix)."""
    name = PREFIX + run_id
    try:
        for line in open(STATE / "submissions.jsonl"):
            r = json.loads(line)
            if r["run_id"] == run_id and r["rc"] == 0:
                name = r["job"]
    except FileNotFoundError:
        pass
    return name


def logs(run_id: str, n: str = "200", substring: str | None = None, job: str | None = None) -> str:
    extra = ["--substring", substring] if substring else []
    done = iris("job", "logs", USER + (job or job_name(run_id)), "--max-lines", n, "--tail", *extra, timeout=240)
    return done.stdout + done.stderr


def collect(run_id: str, job: str | None = None, out_dir: Path | None = None) -> dict:
    text = logs(run_id, "100000", "LOSSCAST_", job=job)
    evals, train, meta = {}, {}, {}
    for line in text.splitlines():
        i = line.find("LOSSCAST_")
        if i < 0:
            continue
        tag, _, payload = line[i:].partition(" ")
        try:
            rec = json.loads(payload)
        except Exception:
            continue
        if tag == "LOSSCAST_EVAL":
            evals[int(rec["step"])] = rec
        elif tag == "LOSSCAST_TRAIN":
            train[str(rec["step"])] = rec["loss"]
        elif tag in ("LOSSCAST_START", "LOSSCAST_DONE", "LOSSCAST_FATAL"):
            meta[tag] = rec
            if tag == "LOSSCAST_START":
                meta["n_starts"] = meta.get("n_starts", 0) + 1
        elif tag == "LOSSCAST_RESUME":
            meta.setdefault("resumes", []).append({"evals_before": rec.get("eval_steps"),
                                                   "after_eval_step": max(evals) if evals else None})
    out = {"run_id": run_id, "eval": {str(k): evals[k] for k in sorted(evals)},
           "train": dict(sorted(train.items(), key=lambda kv: int(kv[0]))), **meta}
    od = out_dir or STATE
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{run_id}.curve.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "submit":
        dry = "--dry" in args
        suffix = next((a.split("=", 1)[1] for a in args if a.startswith("--suffix=")), "")
        for p in [a for a in args if not a.startswith("--")]:
            submit(p, dry, suffix)
    elif cmd == "status":
        for r in our_jobs():
            print(*r)
    elif cmd == "logs":
        print(logs(args[0], args[1] if len(args) > 1 else "200", args[2] if len(args) > 2 else None))
    elif cmd == "collect":
        out = collect(args[0])
        for k, v in out["eval"].items():
            print(k, {kk: round(vv, 4) for kk, vv in v.items() if kk.startswith("eval/")})
        print({k: v for k, v in out.items() if k != "eval"})
    elif cmd == "cancel":
        assert args[0] and "/" not in args[0]
        print(iris("job", "cancel", USER + job_name(args[0])).stdout)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
