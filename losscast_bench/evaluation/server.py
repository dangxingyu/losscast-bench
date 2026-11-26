"""v1 eval server (EVAL_SPEC 5.3): run a submitted predictor on hidden configs in the sandbox and score it.

Steps
  1. load + verify the targets (test: manifest with sha256 of every file; val dry run: the public split);
  2. write ``requests.jsonl`` (allowlisted config fields and code files, opaque ids) into a fresh scratch dir;
  3. copy the submission into the scratch dir and run ``python predict.py --requests requests.jsonl
     --public-data <dir> --out predictions.json`` in the sandbox (no network, no GPU, CPU/memory caps, model-track
     defaults 4 threads / 16 GB / 2 CPU-hours), public data and the losscast_bench package read-only;
  4. map request ids back, validate fail-closed, score (v1 metrics, bootstrap CIs, floors);
  5. write ``result.json`` (family-level aggregates only), ``private_result.json`` (per-config rows), and append
     one line to ``submissions.log`` (no silent best-of-N).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..sandbox import Limits, SandboxSpec, run as sandbox_run
from .requests import build_requests
from .targets import targets_from_manifest, targets_from_split
from .v1 import SubmissionError, Target, parse_prediction_file, public_result, score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _git_commit() -> str:
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "losscast_bench",
                                "scripts"], capture_output=True, text=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _dir_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


RATE_LIMIT_DAYS = 7


def _submitter(meta: dict) -> str:
    """Identity for the rate limit. The operator should pass the account identity (``submitter=``); falling back to
    the submission's own authors/name can be bypassed by renaming."""
    if meta.get("_submitter"):
        return meta["_submitter"]
    return "|".join(sorted(meta.get("authors") or [])) or meta.get("name", "?")


def _check_rate_limit(workdir: Path, meta: dict) -> None:
    """EVAL_SPEC 5.3: at most one test evaluation per submitter per 7 days (every attempt counts, scored or not)."""
    log = workdir / "submissions.log"
    if not log.exists():
        return
    who = _submitter(meta)
    now = _dt.datetime.now()
    for ln in log.read_text().splitlines():
        e = json.loads(ln)
        if e.get("submitter") != who or not str(e.get("targets", "")).startswith("test"):
            continue
        t = _dt.datetime.strptime(e["t"], "%Y%m%d_%H%M%S")
        if (now - t).days < RATE_LIMIT_DAYS:
            raise PermissionError(f"submitter {who!r} already evaluated on test at {e['t']}; next allowed after "
                                  f"{(t + _dt.timedelta(days=RATE_LIMIT_DAYS)).isoformat()}")


def score_request_predictions(pred_path: Path, mapping: dict[str, str], targets: dict, n_boot: int = 2000,
                              parts: Optional[dict[str, str]] = None):
    """Validate + score predictions keyed by request id (fail-closed). Returns (public score, private rows).
    Validation runs in request-id space, so no error message can name a hidden config."""
    preds_raw, perr = parse_prediction_file(pred_path)
    t_rq = {r: Target(config_id=r, family=targets[c].family, total_steps=targets[c].total_steps,
                      seeds=targets[c].seeds, steps=targets[c].steps) for r, c in mapping.items()}
    groups = {r: parts[c] for r, c in mapping.items() if c in parts} if parts else None
    res = score(preds_raw, t_rq, n_boot=n_boot, parse_errors=perr, groups=groups)
    private = {"per_config": [dict(row, config_id=mapping[row["config_id"]]) for row in res["per_config"]],
               "per_config_unstable": [dict(row, config_id=mapping[row["config_id"]])
                                       for row in res.get("per_config_unstable", [])],
               "request_map": mapping}
    return public_result(res), private


def evaluate_submission(submission: Path, workdir: Path, *, manifest: Optional[Path] = None,
                        split: Optional[str] = None, families: Optional[set[str]] = None,
                        public_data: Optional[Path] = None, python: str, limits: Optional[Limits] = None,
                        n_boot: int = 2000, label: str = "", isolation: str = "ns",
                        admin_override: bool = False, submitter: Optional[str] = None) -> dict:
    submission, workdir = Path(submission).resolve(), Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((submission / "submission.json").read_text())
    if submitter:
        meta["_submitter"] = submitter
    if manifest and not admin_override:
        _check_rate_limit(workdir, meta)
    # 1. targets
    if manifest:
        targets, man = targets_from_manifest(Path(manifest), verify=True)
        run_dirs = {c["config_id"]: (Path(manifest).parent / c["config"]).parent for c in man["configs"]}
        version = "test:" + str(man.get("version", "unknown"))
        parts = {c["config_id"]: c.get("part", "A") for c in man["configs"]}
    else:
        targets = targets_from_split(split)
        run_dirs = {k: REPO_ROOT / "data" / split / k for k in targets}
        version = f"public:{split}"
        parts = None
    if families:
        targets = {k: t for k, t in targets.items() if t.family in families}
    # 2. requests (in a scratch dir the predictor can read)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    scratch = workdir / f"run_{stamp}" / "scratch"
    scratch.mkdir(parents=True)
    mapping = build_requests(run_dirs, targets, scratch)
    (scratch.parent / "request_map.json").write_text(json.dumps(mapping))  # outside scratch: private
    # 3. run the predictor
    shutil.copytree(submission, scratch / "submission", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    lim = limits or Limits(cpu_seconds_call=2 * 3600, wall_seconds_call=3 * 3600, mem_bytes=16 << 30,
                           rss_bytes_total=16 << 30, threads=4, session_cpu_seconds=2 * 3600)
    pub = Path(public_data or REPO_ROOT / "data").resolve()
    spec = SandboxSpec(bundle=[], scratch=str(scratch), log_dir=str(scratch.parent / "logs"), python=python,
                       limits=lim, guard=False, extra_ro=[str(pub)], pythonpath=[str(REPO_ROOT)], isolation=isolation)
    rec = sandbox_run(spec, "submission/predict.py",
                      ["--requests", str(scratch / "requests.jsonl"), "--public-data", str(pub),
                       "--out", str(scratch / "predictions.json")], label=label or meta.get("name", ""))
    result = {"isolation": isolation, "submission": meta, "submission_sha256": _dir_sha(submission), "targets_version": version,
              "scorer_commit": _git_commit(), "evaluated_at": stamp,
              "resources": {k: rec.get(k) for k in ("status", "exit_code", "kill_reason", "cpu_seconds",
                                                     "peak_rss_bytes", "wall_seconds")},
              "families_requested": sorted({t.family for t in targets.values()}), "n_requests": len(targets)}
    # 4. validate + score
    status = "scored"
    try:
        if rec["status"] != "ok":
            raise SubmissionError([f"predictor did not finish: {rec['status']} "
                                   f"({rec.get('kill_reason') or rec.get('reason') or rec.get('exit_code')})"])
        result["score"], private = score_request_predictions(scratch / "predictions.json", mapping, targets, n_boot,
                                                               parts)
    except SubmissionError as e:
        status = "rejected"
        result["rejected"] = e.errors[:50]
        private = {"request_map": mapping}
    except Exception as e:  # noqa: BLE001  -- never lose an attempt: log it as an error, do not re-raise
        status = "error"
        result["rejected"] = [f"scoring failed: {type(e).__name__}"]
        private = {"request_map": mapping, "exception": repr(e)[:2000]}
    result["status"] = status
    out_dir = scratch.parent
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, allow_nan=False, default=str))
    (out_dir / "private_result.json").write_text(json.dumps(private))
    with open(workdir / "submissions.log", "a") as f:
        f.write(json.dumps({"t": stamp, "name": meta.get("name"), "submitter": _submitter(meta),
                            "admin_override": admin_override, "track": meta.get("track"), "status": status,
                            "targets": version, "sha": result["submission_sha256"][:16],
                            "macro_cmae": (result.get("score") or {}).get("macro", {}).get("metrics", {}).get("cmae"),
                            "dir": str(out_dir)}) + "\n")
    return result
