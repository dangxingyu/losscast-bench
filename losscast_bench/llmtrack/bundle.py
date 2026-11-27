"""Build an LLM-track session: the bundle a predictor sees plus the harness-side files.

Layout (LLM_TRACK 1.1, 1.4):

    <session>/
      meta.json, policy.json      harness side (never visible to the agent)
      requests.json               request_id -> run_id map (harness side)
      settings.json               Claude Code settings for the agent process (PreToolUse gate hook)
      bin/lc-sandbox              T1 only: sandbox launcher (the only permitted shell command)
      logs/                       gate decisions, sandbox ledger, archived scripts
      run/                        <- the agent's working directory; nothing else is readable
        bundle/                   read-only material
          TASK.md                 fixed instructions for the tier (sha256 recorded in meta.json)
          docs/                   data format + metric definition (no leaderboard numbers)
          public/<split>/<run>/   config.json, losses.json, model.py, optimizer.py (allowlist)
          public/index.csv        one row per public run: flattened config + loss at curve fractions
          targets/<request_id>/   config.json (run_id/seed removed), model.py, optimizer.py, eval_steps.json
          targets/index.csv
        out/                      writable: predictions.json, notes.md (T1 also scratch/)

Public files are real copies (~90 MB per session; no symlinks that resolve outside the bundle, and
no hard links, so later in-place edits of the repo data cannot change a session's material). Leakage rule (LLM_TRACK 1.3): target runs, and every public run that
shares a target's config up to run_id/seed or its run_id up to the trailing hash
suffix, are removed from the public splits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from ..schema import RunConfig

REPO = Path(__file__).resolve().parents[2]
PUBLIC_FILES = ("config.json", "losses.json", "model.py", "optimizer.py")
TARGET_FILES = ("model.py", "optimizer.py")
# extra holds outcome fields in some sources (nanochat: val_bpb = final validation bits per byte)
STRIP_TARGET_KEYS = ("run_id", "seed", "extra")
HARNESS_VERSION = "llmtrack-0.2"

CAPS = {
    "T0": {"wall_seconds": 3600, "input_tokens": 3_000_000, "output_tokens": 200_000},
    "T1": {"wall_seconds": 3600, "input_tokens": 3_000_000, "output_tokens": 200_000,
           # pilot caps for the local (login-node) backend, set by the lead for the 2026-11-26 pilot:
           # 120 CPU-s per call, 10 CPU-min per session (LLM_TRACK's 600 CPU-s / 2 CPU-h are for the eval
           # server). The Iris backend used 300 CPU-s / 2 CPU-h (a call must fit in the 10-min Bash timeout).
           "cpu_seconds_per_call": 120, "cpu_seconds_total": 600, "wall_seconds_per_call": 300,
           "memory_bytes": 8 * 1024**3, "nproc": 64, "threads": 4, "scratch_bytes": 2 * 1024**3,
           "max_output_bytes": 20000},
}
# Iris backend (spec 3.1 caps, except per call: one call has to fit, with Iris queueing, inside Claude
# Code's 10-minute Bash timeout, so 300 CPU-s / 5 min wall per call instead of 600 CPU-s / 15 min).
IRIS_T1_CAPS = {"cpu_seconds_per_call": 300, "cpu_seconds_total": 7200, "wall_seconds_per_call": 300}


def canonical(cfg: dict) -> str:
    return json.dumps({k: v for k, v in cfg.items() if k not in ("run_id", "seed", "extra")}, sort_keys=True)


def _flatten(d: dict, pre: str = "") -> dict:
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(_flatten(v, pre + k + "."))
        else:
            o[pre + k] = v
    return o


LENGTH_KEYS = ("schedule.total_steps", "data.tokens_total")


def sibling_key(cfg: dict) -> str:
    """Config identity up to seed: everything except run_id/seed/extra and the run length, which for
    re-runs of the same recipe differs by a few steps (it is derived from the logged length)."""
    f = _flatten({k: v for k, v in cfg.items() if k not in ("run_id", "seed", "extra")})
    return json.dumps({k: v for k, v in f.items() if k not in LENGTH_KEYS}, sort_keys=True)


def is_sibling(a: dict, b: dict, tol: float = 0.01) -> bool:
    """Same recipe up to seed: identical config except run length within `tol` (relative)."""
    if sibling_key(a) != sibling_key(b):
        return False
    fa, fb = _flatten(a), _flatten(b)
    for k in LENGTH_KEYS:
        x, y = fa.get(k), fb.get(k)
        if x != y and not (isinstance(x, (int, float)) and isinstance(y, (int, float)) and x
                           and abs(x - y) / abs(x) <= tol):
            return False
    return True


def run_prefix(run_id: str) -> str:
    """run_id without a trailing '-<hex6>' hash (Marin) or '_seed<N>' suffix."""
    return re.sub(r"(-[0-9a-f]{6}|_seed\d+|-s\d+)$", "", run_id)


def family(run_id: str) -> str:
    """Public family label used for the per-family index files (the target's family is not revealed)."""
    for k in ("marin", "steplaw", "nanochat"):
        if k in run_id:
            return k
    return "other"


def _flat(cfg: dict) -> dict:
    m, o, d, s = cfg.get("model", {}), cfg.get("optimizer", {}), cfg.get("data", {}), cfg.get("schedule", {})
    rc = RunConfig.from_dict({**cfg, "run_id": cfg.get("run_id", "x")})
    return {
        "n_layers": m.get("n_layers"), "d_model": m.get("d_model"), "n_heads": m.get("n_heads"),
        "n_kv_heads": m.get("n_kv_heads"), "d_ff": m.get("d_ff"), "vocab_size": m.get("vocab_size"),
        "activation": m.get("activation"), "tied_embeddings": m.get("tied_embeddings"),
        "n_params_cfg": cfg.get("n_params"), "n_params_nonembed_approx": rc.model.n_params_approx,
        "optimizer": o.get("name"), "lr": o.get("lr"), "weight_decay": o.get("weight_decay"),
        "beta1": o.get("beta1"), "beta2": o.get("beta2"), "eps": o.get("eps"), "grad_clip": o.get("grad_clip"),
        "dataset": d.get("dataset"), "tokenizer": d.get("tokenizer"), "eval_dataset": d.get("eval_dataset"),
        "seq_len": d.get("seq_len"), "batch_tokens": d.get("batch_tokens"), "tokens_total": d.get("tokens_total"),
        "lr_schedule": s.get("lr_schedule"), "warmup_steps": s.get("warmup_steps"),
        "total_steps": s.get("total_steps"), "cooldown_steps": s.get("cooldown_steps"),
        "warmdown_ratio": s.get("warmdown_ratio"), "final_lr_ratio": s.get("final_lr_ratio"),
    }


def _curve_cols(losses: dict) -> dict:
    steps = sorted(int(k) for k in losses)
    last = steps[-1]
    out = {"n_points": len(steps), "first_step": steps[0], "final_step": last}
    for frac in (0.1, 0.25, 0.5, 0.75):
        s = min(steps, key=lambda x: abs(x - frac * last))
        out[f"loss_at_{int(frac * 100)}pct"] = round(losses[str(s)], 5)
    out["loss_final"] = round(losses[str(last)], 5)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def build_session(session: Path, tier: str, target_ids: list[str], target_split: str = "val",
                  public_splits: tuple[str, ...] = ("train", "val"), data_dir: Path = REPO / "data",
                  request_prefix: str = "r", model: str = "", grid: str = "logged",
                  sandbox_venv: str | None = None, sandbox_backend: str = "local",
                  link_public: bool = False, iris_task_image: str | None = None,
                  cap_overrides: dict | None = None, exclude_public: str | None = None) -> dict:
    """link_public: hard-link public files instead of copying. Only for a frozen, read-only snapshot of the
    data (a separate copy, never the repo's data/ itself), so in-place repo edits cannot reach a session."""
    assert tier in ("T0", "T1"), tier
    if link_public and Path(data_dir).resolve() == (REPO / "data").resolve():
        raise ValueError("link_public needs a frozen snapshot of the data, not the repo's data/")
    session = session.resolve()
    if session.exists():
        raise FileExistsError(f"session exists: {session}")
    run = session / "run"
    bundle = run / "bundle"
    for p in ("logs/scripts", "run/bundle/public", "run/bundle/targets", "run/bundle/docs", "run/out"):
        (session / p).mkdir(parents=True)
    if tier == "T1":
        (run / "out" / "scratch").mkdir()

    # Leakage rule: drop targets and their config/run-id siblings from every public split.
    tcfg = {rid: json.loads((data_dir / target_split / rid / "config.json").read_text()) for rid in target_ids}
    t_sib = {}
    for c in tcfg.values():
        t_sib.setdefault(sibling_key(c), []).append(c)
    t_prefix = {run_prefix(r) for r in target_ids}
    removed = []
    rows = []
    for split in public_splits:
        for rd in sorted((data_dir / split).iterdir()):
            if not (rd / "config.json").exists():
                continue
            cfg = json.loads((rd / "config.json").read_text())
            if exclude_public and re.search(exclude_public, rd.name):
                removed.append(f"{split}/{rd.name} (ablation)")
                continue
            if rd.name in tcfg or run_prefix(rd.name) in t_prefix or any(
                    is_sibling(cfg, c) for c in t_sib.get(sibling_key(cfg), [])):
                removed.append(f"{split}/{rd.name}")
                continue
            dst = bundle / "public" / split / rd.name
            dst.mkdir(parents=True)
            for fn in PUBLIC_FILES:
                if (rd / fn).exists():
                    # real copies: hard links would let in-place edits of the repo data change a
                    # running session's material (this happened during the 2026-11-26 pilot)
                    if link_public:
                        os.link(rd / fn, dst / fn)
                    else:
                        shutil.copyfile(rd / fn, dst / fn)
            row = {"split": split, "run_id": rd.name, **_flat(cfg)}
            if (rd / "losses.json").exists():
                row.update(_curve_cols(json.loads((rd / "losses.json").read_text())))
            rows.append(row)
    _write_csv(bundle / "public" / "index.csv", rows)
    for fam in sorted({family(r["run_id"]) for r in rows}):
        _write_csv(bundle / "public" / f"index_{fam}.csv", [r for r in rows if family(r["run_id"]) == fam])

    # Targets under opaque request ids; config without run_id/seed; logged eval grid (steps only).
    requests = {}
    trows = []
    for i, rid in enumerate(target_ids):
        req = f"{request_prefix}{i:02d}"
        requests[req] = rid
        src = data_dir / target_split / rid
        dst = bundle / "targets" / req
        dst.mkdir()
        cfg = {k: v for k, v in tcfg[rid].items() if k not in STRIP_TARGET_KEYS}
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        for fn in TARGET_FILES:
            if (src / fn).exists():
                shutil.copyfile(src / fn, dst / fn)
        if grid == "logged" and (src / "losses.json").exists():
            steps = sorted(int(k) for k in json.loads((src / "losses.json").read_text()))
        else:
            steps = RunConfig.from_dict(tcfg[rid]).eval_steps
        (dst / "eval_steps.json").write_text(json.dumps(steps) + "\n")
        trows.append({"request_id": req, **_flat(cfg), "n_eval_steps": len(steps)})
    _write_csv(bundle / "targets" / "index.csv", trows)
    (session / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")

    # Docs: data format and metric definition only.
    shutil.copyfile(REPO / "docs" / "data.md", bundle / "docs" / "data.md")
    (bundle / "docs" / "metric.md").write_text(METRIC_MD)

    caps = dict(CAPS[tier])
    if tier == "T1" and sandbox_backend == "iris":
        caps.update(IRIS_T1_CAPS)
    caps.update(cap_overrides or {})
    policy = {
        "session": session.name, "tier": tier, "session_dir": str(session), "run_dir": str(run),
        "bundle": str(bundle), "out": str(run / "out"), "caps": caps,
        "read_roots": [str(bundle), str(run / "out")],
        "write_files": [str(run / "out" / "predictions.json"), str(run / "out" / "notes.md")],
        "write_roots": [str(run / "out" / "scratch")] if tier == "T1" else [],
        "tool_results_root": str(Path(os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude"))) / "projects"),
    }
    if tier == "T1":
        # venv with numpy/scipy/scikit-learn/pandas built from a system python (uv venv -p /usr/bin/python3)
        venv_s = sandbox_venv or os.environ.get("LOSSCAST_SANDBOX_VENV")
        if not venv_s:
            raise SystemExit("T1 needs a sandbox venv: pass sandbox_venv or set LOSSCAST_SANDBOX_VENV")
        venv = Path(venv_s)
        policy["venv"] = str(venv)
        (session / "bin").mkdir()
        sb = session / "bin" / "lc-sandbox"
        sb.write_text(f"#!/bin/sh\nexec /usr/bin/python3 -I '{Path(__file__).parent / 'lcbox.py'}' "
                      f"--session '{session}' \"$@\"\n")
        sb.chmod(0o755)
        policy["sandbox"] = str(sb)
        policy["sandbox_backend"] = sandbox_backend
        if sandbox_backend == "iris" and iris_task_image:
            policy["iris_task_image"] = iris_task_image
            policy["sandbox_env"] = ("Python 3.13 + numpy, scipy, scikit-learn, pandas, statsmodels, matplotlib "
                                     "(each call runs as a fresh remote CPU job, so allow ~1-2 min per call)")
    (session / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    (bundle / "TASK.md").write_text(render_task(policy, len(rows), len(target_ids)))
    gate = Path(__file__).parent / "gate.py"
    (session / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [
        {"type": "command", "command": f"/usr/bin/python3 -I {gate} --policy {session / 'policy.json'}"}]}]}},
        indent=2) + "\n")

    manifest = hashlib.sha256()
    for p in sorted(bundle.rglob("*")):
        if p.is_file():
            manifest.update(str(p.relative_to(bundle)).encode())
            manifest.update(_sha(p).encode())
    meta = {
        "session": session.name, "tier": tier, "model": model, "harness_version": HARNESS_VERSION,
        "git_commit": _git_commit(), "task_sha256": _sha(bundle / "TASK.md"),
        "bundle_manifest_sha256": manifest.hexdigest(), "targets": requests, "target_split": target_split,
        "public_splits": list(public_splits), "n_public_runs": len(rows), "removed_from_public": removed,
        "exclude_public": exclude_public,
        "caps": caps, "grid": grid, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (session / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


METRIC_MD = """# Metric (EVAL_SPEC section 3, val variant)

For each target run c with logged checkpoints T_c (listed in eval_steps.json):
- scored checkpoints T*_c = {t in T_c : t >= 0.1 * total_steps} (the last 90% of training)
- curve error e_c = mean over T*_c of |p_c(t) - y_c(t)|            (primary, averaged over runs)
- final error eF_c = |p_c(t_F) - y_c(t_F)|, t_F = last checkpoint
- Huber h_c = mean over T*_c of huber_0.01(p_c(t) - y_c(t))
Per source (ncpl_marin, ncpl_steplaw, nanochat) every run weighs 1. Final rho = Spearman correlation of
predicted vs true final losses within a source. Losses are cross-entropy in nats.
Fail-closed: a finite positive prediction is required at EVERY step of eval_steps.json (also the first 10%),
for every target; otherwise the whole submission is not scored.
"""


def render_task(policy: dict, n_public: int, n_targets: int) -> str:
    tier = policy["tier"]
    L = [
        f"# LossCast-Bench LLM-predictor track, tier {tier}",
        "",
        "## Task",
        f"Predict the pretraining loss curve of each of the {n_targets} target runs in `bundle/targets/<request_id>/`",
        "from its recipe alone. Each target has `config.json` (architecture, optimizer, data, schedule),",
        "`model.py`/`optimizer.py` when the contributor provided code, and `eval_steps.json` (the steps to predict).",
        "The loss is cross-entropy in nats on `data.eval_dataset` (`c4_en` = held-out C4 for Marin-family runs;",
        "`train` = training loss for StepLaw- and nanochat-family runs). Losses are only comparable across runs",
        "with the same tokenizer and eval_dataset.",
        "",
        "## Material (all paths relative to your working directory)",
        f"- `bundle/public/<split>/<run_id>/`: {n_public} public runs with `config.json`, `losses.json`",
        "  (`{\"step\": loss}`) and code where available. This is all the training data there is.",
        "- `bundle/public/index.csv`: one row per public run (flattened config, loss at 10/25/50/75% of training",
        "  and final loss); the same rows split by family in `index_marin.csv`, `index_steplaw.csv`,",
        "  `index_nanochat.csv`. Use them (Read with offset/limit, or Grep) to find run ids: there is no",
        "  directory-listing tool.",
        "- `bundle/targets/index.csv`: flattened target configs. `bundle/docs/`: data format and the metric.",
        "",
        "## Output (required, fail-closed)",
        "Write `out/predictions.json`:",
        "```json",
        '{"runs": [{"run_id": "<request_id>", "predictions": {"<step>": <loss>, ...}}, ...]}',
        "```",
        "One entry per request_id, a finite positive float for EVERY step in its `eval_steps.json` (string keys).",
        "A missing run or step voids the whole submission. Write a complete first version early and refine it:",
        "if the session hits a cap, whatever `out/predictions.json` holds at that moment is scored.",
        "Also write `out/notes.md`: your method in a few lines and, per request_id, the final-loss estimate with a",
        "one-line rationale.",
        "",
        "Scoring (see `bundle/docs/metric.md`): mean absolute error over the last 90% of each curve (primary),",
        "final-loss absolute error, Spearman rho of final losses, per source; each run weighs 1.",
        "",
        "## Caps",
        f"- {policy['caps']['wall_seconds'] // 60} min wall time; {policy['caps']['input_tokens'] // 10**6}M input tokens"
        f" (incl. cache reads) and {policy['caps']['output_tokens'] // 1000}k output tokens.",
        "- Tokens and wall time per prediction are reported next to your score.",
        "",
        "## Rules of this tier (enforced by the harness; executed violations void the session)",
    ]
    if tier == "T0":
        L += [
            "- T0 = reasoning only. Tools: Read (and Glob/Grep if present) inside `bundle/` and `out/`;",
            "  Write only `out/predictions.json` and `out/notes.md`. No shell, no code execution, no web,",
            "  no subagents. Arithmetic is done in writing.",
        ]
    else:
        c = policy["caps"]
        L += [
            "- T1 = numerics. Tools: Read (and Glob/Grep if present) inside `bundle/` and `out/`; Write only",
            "  `out/predictions.json`, `out/notes.md` and files under `out/scratch/`; Bash ONLY as",
            "  `lc-sandbox python out/scratch/<script>.py [plain args]` (no pipes, `;`, redirects or other commands).",
            "- lc-sandbox runs the script with cwd = your working directory, "
            + policy.get("sandbox_env", "Python 3.12 + numpy, scipy, scikit-learn, pandas") + ";",
            "  no network, no GPU; only `bundle/` (read-only) and `out/` (writable) are",
            "  visible. Scripts may write `out/predictions.json`, `out/notes.md` and files under `out/scratch/`.",
            "- Pass `timeout: 600000` to the Bash tool for long scripts.",
            f"- Caps per call: {c['cpu_seconds_per_call']} CPU-s, {c['wall_seconds_per_call'] // 60} min wall, "
            f"{c['memory_bytes'] // 1024**3} GB memory, {c['threads']} threads; {c['cpu_seconds_total']} CPU-s"
            " per session in total. Every script is archived and audited.",
            "- Allowed: reading code as text; analytic parameter/FLOP/token counts; schedule simulation; fitting any",
            "  regressor (power laws, GBMs, GPs, small MLPs) whose inputs are config fields, derived features or",
            "  loss-curve values; toy optimization models with no token input.",
            "- Forbidden: running, training or simulating the target model or any shrunk/proxy copy (any network",
            "  whose input is token ids, text or sequences of embeddings); executing code from any `model.py` or",
            "  `optimizer.py`; applying an optimizer to such a network.",
        ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Build an LLM-track session directory.")
    ap.add_argument("--session", required=True, help="session directory to create (outside the repo)")
    ap.add_argument("--tier", required=True, choices=["T0", "T1"])
    ap.add_argument("--targets", required=True, help="JSON file with {run_ids: [...]}")
    ap.add_argument("--batch", type=int, default=None, help="use only batch i of the targets file's batches")
    ap.add_argument("--target-split", default="val")
    ap.add_argument("--public", default="train,val")
    ap.add_argument("--model", default="")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    a = ap.parse_args()
    t = json.loads(Path(a.targets).read_text())
    ids = t["batches"][a.batch] if a.batch is not None else t["run_ids"]
    prefix = f"b{a.batch}r" if a.batch is not None else "r"
    meta = build_session(Path(a.session), a.tier, ids, a.target_split, tuple(a.public.split(",")),
                         Path(a.data_dir), request_prefix=prefix, model=a.model)
    print(json.dumps({k: v for k, v in meta.items() if k != "removed_from_public"}, indent=2))
    print(f"removed from public: {len(meta['removed_from_public'])}")


if __name__ == "__main__":
    main()
