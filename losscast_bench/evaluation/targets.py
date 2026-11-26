"""Build v1 ``Target`` objects from run directories (public splits) or a frozen test manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from .v1 import Target

REPO_DATA = Path(__file__).resolve().parent.parent.parent / "data"


def source_of(run_id: str) -> str:
    """Val/train 'family' = data source, from the run-id prefix."""
    for p in ("ncpl_marin", "ncpl_steplaw", "nanochat"):
        if run_id.startswith(p):
            return p
    return run_id.split("_")[0]


def _load_losses(p: Path) -> dict[int, float]:
    with open(p) as f:
        return {int(k): float(v) for k, v in json.load(f).items()}


def targets_from_split(split: str = "val", data_dir: Optional[Path] = None,
                       only: Optional[set[str]] = None, pair_seeds: bool = False) -> dict[str, Target]:
    """Targets for a public split.

    Default: one Target per run directory, keyed by run id, family = ``config["family"]`` if present, else the
    run-id source (ncpl_marin / ncpl_steplaw / nanochat), one seed.
    ``pair_seeds=True``: runs that carry ``config_id`` are grouped by (family, config_id) into one multi-seed Target
    keyed ``"<family>/<config_id>"`` (so public 2-seed fleet configs get a floor); ``Target.run_ids`` lists the runs.
    Use ``collapse_run_predictions`` to turn run-keyed predictions into config-keyed ones.
    """
    base = Path(data_dir) if data_dir else REPO_DATA
    groups: dict[str, list] = {}
    meta: dict[str, tuple] = {}
    for d in sorted((base / split).iterdir()):
        if not (d / "config.json").exists() or not (d / "losses.json").exists():
            continue
        if only is not None and d.name not in only:
            continue
        with open(d / "config.json") as f:
            cfg = json.load(f)
        fam = cfg.get("family") or source_of(d.name)
        key = f"{fam}/{cfg['config_id']}" if (pair_seeds and cfg.get("config_id")) else d.name
        losses = _load_losses(d / "losses.json")
        total = (cfg.get("schedule") or {}).get("total_steps") or max(losses)
        groups.setdefault(key, []).append((d.name, losses))
        meta[key] = (fam, int(total))
    out = {}
    for key, runs in groups.items():
        fam, total = meta[key]
        t = Target(config_id=key, family=fam, total_steps=total, seeds=[r[1] for r in runs])
        t.run_ids = [r[0] for r in runs]
        out[key] = t
    return out


def collapse_run_predictions(preds: dict[str, dict[int, float]], targets: dict[str, Target]) -> dict:
    """Run-keyed predictions -> config-keyed (mean over the config's runs; a missing run makes the config missing,
    so validation fails closed)."""
    out = {}
    for key, t in targets.items():
        rids = getattr(t, "run_ids", [key])
        if not all(r in preds for r in rids):
            continue
        steps = set.intersection(*(set(preds[r]) for r in rids))
        out[key] = {s: sum(preds[r][s] for r in rids) / len(rids) for s in steps}
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def targets_from_manifest(manifest_path: Path, verify: bool = True) -> tuple[dict[str, Target], dict]:
    """Load a frozen test manifest (EVAL_SPEC 2.4).

    Manifest format::

        {"version": "v1.0", "frozen_at": "...", "scorer_commit": "...",
         "configs": [{"config_id": "c0001", "family": "A-MARIN", "part": "A",
                      "config": "relative/path/config.json",
                      "seeds": [{"seed": 1, "losses": "rel/path/losses.json", "sha256": "..."}, ...],
                      "config_sha256": "..."}]}

    With ``verify`` every file hash is checked and any mismatch raises (fail-closed).
    """
    manifest_path = Path(manifest_path)
    root = manifest_path.parent
    with open(manifest_path) as f:
        man = json.load(f)
    out, bad = {}, []
    for c in man["configs"]:
        cpath = root / c["config"]
        if verify and sha256_file(cpath) != c["config_sha256"]:
            bad.append(f"{c['config_id']}: config hash mismatch")
        with open(cpath) as f:
            cfg = json.load(f)
        seeds = []
        for s in c["seeds"]:
            lp = root / s["losses"]
            if verify and sha256_file(lp) != s["sha256"]:
                bad.append(f"{c['config_id']} seed {s.get('seed')}: losses hash mismatch")
            if verify:
                for fn, h in (s.get("files") or {}).items():  # every copied file (configs, code, meta)
                    fp = lp.parent / fn
                    if not fp.exists() or sha256_file(fp) != h:
                        bad.append(f"{c['config_id']} seed {s.get('seed')}: {fn} hash mismatch or missing")
            seeds.append(_load_losses(lp))
        total = (cfg.get("schedule") or {}).get("total_steps")
        out[c["config_id"]] = Target(config_id=c["config_id"], family=c["family"], total_steps=total, seeds=seeds,
                                     steps=c.get("steps") or [])
    if bad:
        raise RuntimeError("manifest verification failed: " + "; ".join(bad[:10]))
    return out, man
