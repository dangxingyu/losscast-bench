"""v1 run validation (DATA_FLEET section 1-2) and test-manifest freezing (EVAL_SPEC 2.3-2.4).

``check_run(dir)``        -> (errors, warnings) for one run directory.
``freeze_manifest(...)``  -> collects hidden runs, pairs seeds by (family, config_id), applies the EVAL_SPEC drop
                             rules, copies the JSON files into ``<out>/runs/`` and writes ``<out>/manifest.json``
                             with sha256 of every file, plus ``<out>/freeze_report.json`` (what was dropped, why).
The manifest is what ``targets_from_manifest`` (and so the scorer and the eval server) reads; it never leaves the
private side.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional

from .targets import sha256_file

REQUIRED_FILES = ("config.json", "losses.json", "meta.json", "model.py")
SEED_ONLY_KEYS = ("run_id", "seed", "config_id_full")  # keys allowed to differ between the seeds of one config
MAX_FINAL_SEED_GAP = 0.1


def _load(p: Path):
    with open(p) as f:
        return json.load(f)


def check_run(d: Path, min_evals: int = 20) -> tuple[list[str], list[str]]:
    d = Path(d)
    err, warn = [], []
    for f in REQUIRED_FILES:
        if not (d / f).exists():
            err.append(f"missing {f}")
    if err:
        return err, warn
    cfg, meta = _load(d / "config.json"), _load(d / "meta.json")
    try:
        losses = {int(k): float(v) for k, v in _load(d / "losses.json").items()}
    except (ValueError, TypeError) as e:
        return [f"losses.json unparsable: {e}"], warn
    for k in ("family", "config_id", "seed", "model", "optimizer", "data", "schedule"):
        if k not in cfg:
            err.append(f"config.json lacks '{k}'")
    if meta.get("split") not in ("public", "hidden"):
        err.append(f"meta.split must be public|hidden, got {meta.get('split')!r}")
    for k in ("family", "config_id", "seed"):
        if k in cfg and k in meta and cfg[k] != meta[k]:
            err.append(f"config.{k}={cfg[k]!r} != meta.{k}={meta[k]!r}")
    bad = [s for s, v in losses.items() if not math.isfinite(v) or v <= 0]
    if bad:
        err.append(f"{len(bad)} non-finite or non-positive losses (first steps {sorted(bad)[:3]})")
    if 0 not in losses:
        err.append("no step-0 eval")
    total = (cfg.get("schedule") or {}).get("total_steps")
    if total is None:
        err.append("schedule.total_steps missing")
    elif losses and max(losses) != total:
        err.append(f"final eval step {max(losses)} != total_steps {total}")
    if len(losses) < min_evals:
        warn.append(f"only {len(losses)} evals (< {min_evals})")
    for k in ("n_params", "n_params_nonembed", "code_commit", "eval_every_tokens"):
        if cfg.get(k) is None:
            warn.append(f"config.{k} missing")
    if (d / "train.log").exists():
        warn.append("train.log present (never copied into requests or bundles)")
    return err, warn


def _strip_seed(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in SEED_ONLY_KEYS}


def _part(family: str, part_map: Optional[dict]) -> str:
    if part_map and family in part_map:
        return part_map[family]
    return "B" if family.upper().startswith("B-") else "A"


def freeze_manifest(roots: list[Path], out: Path, version: str, *, n_seeds: int = 2,
                    part_map: Optional[dict] = None, scorer_commit: str = "unknown") -> dict:
    out = Path(out)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out}/manifest.json exists; a new version needs a new directory")
    runs = []
    for root in roots:
        for meta_p in sorted(Path(root).glob("*/meta.json")):
            d = meta_p.parent
            meta = _load(meta_p)
            if meta.get("split") != "hidden":
                continue
            runs.append(d)
    groups: dict[tuple, list[Path]] = defaultdict(list)
    report = {"dropped": [], "flagged": [], "run_errors": {}, "run_warnings": {}}
    for d in runs:
        e, w = check_run(d)
        if w:
            report["run_warnings"][d.name] = w
        if e:
            report["run_errors"][d.name] = e
            continue
        cfg = _load(d / "config.json")
        groups[(cfg["family"], cfg["config_id"])].append(d)
    configs = []
    (out / "runs").mkdir(parents=True)
    for (fam, cid), ds in sorted(groups.items()):
        ds = sorted(ds, key=lambda p: _load(p / "config.json")["seed"])
        seeds = [_load(p / "config.json")["seed"] for p in ds]
        why = None
        if len(ds) != n_seeds:
            why = f"{len(ds)} complete seed(s), need {n_seeds}"
        elif len(set(seeds)) != len(seeds):
            why = f"duplicate seeds {seeds}"
        else:
            c0 = _strip_seed(_load(ds[0] / "config.json"))
            if any(_strip_seed(_load(p / "config.json")) != c0 for p in ds[1:]):
                why = "seeds differ in config fields other than run_id/seed"
            grids = [sorted(map(int, _load(p / "losses.json"))) for p in ds]
            if any(g != grids[0] for g in grids[1:]):
                why = why or "seeds have different eval step grids"
        if why:
            report["dropped"].append({"family": fam, "config_id": cid, "runs": [p.name for p in ds], "reason": why})
            continue
        finals = [_load(p / "losses.json")[str(max(map(int, _load(p / "losses.json"))))] for p in ds]
        gap = max(finals) - min(finals)
        entry = {"config_id": cid, "family": fam, "part": _part(fam, part_map), "seeds": [],
                 "stability": "unstable" if gap > MAX_FINAL_SEED_GAP else "stable"}
        if gap > MAX_FINAL_SEED_GAP:
            report["flagged"].append({"family": fam, "config_id": cid, "final_seed_gap": gap,
                                      "note": "kept as unstable (excluded from the primary metric, stability table); "
                                              "drop it if review finds a pipeline problem (EVAL_SPEC 2.3)"})
            entry["flag"] = f"final seed gap {gap:.3f} > {MAX_FINAL_SEED_GAP}"
        for p in ds:
            dst = out / "runs" / p.name
            dst.mkdir()
            for f in ("config.json", "losses.json", "meta.json", "model.py", "optimizer.py", "evals.json"):
                if (p / f).exists():
                    shutil.copy2(p / f, dst / f)
            entry["seeds"].append({"seed": _load(p / "config.json")["seed"], "run_id": p.name,
                                   "losses": f"runs/{p.name}/losses.json",
                                   "sha256": sha256_file(dst / "losses.json"),
                                   "files": {f.name: sha256_file(f) for f in sorted(dst.iterdir())}})
        first = out / "runs" / ds[0].name
        entry["config"] = f"runs/{ds[0].name}/config.json"
        entry["config_sha256"] = sha256_file(first / "config.json")
        configs.append(entry)
    man = {"version": version, "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "scorer_commit": scorer_commit, "n_seeds": n_seeds, "configs": configs,
           "families": {f: sum(1 for c in configs if c["family"] == f) for f in sorted({c["family"] for c in configs})}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    report["summary"] = {"hidden_runs_seen": len(runs), "configs_kept": len(configs),
                         "configs_dropped": len(report["dropped"]), "flagged": len(report["flagged"]),
                         "families": man["families"]}
    (out / "freeze_report.json").write_text(json.dumps(report, indent=1))
    return report
