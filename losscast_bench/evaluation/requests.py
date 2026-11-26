"""Requests (what a predictor is given) for the v1 eval server (EVAL_SPEC 5.1).

One request per config::

    {"request_id": "q_<16 hex>", "family": "A-MARIN", "config": {...config.json without identifying fields...},
     "files": {"model.py": "...", "optimizer.py": "..."}, "eval_steps": [0, 1000, ...]}

* ``request_id`` is random (``secrets.token_hex``); the id -> config mapping is written only to the private side.
* ``config`` keeps an allowlist of top-level keys; ``run_id``, ``seed``, wandb ids, notes, paths and anything not on
  the list are dropped. Nested dicts are copied as they are, minus keys that look like seeds or run ids.
* ``files`` holds only ``model.py`` and ``optimizer.py`` (if present). ``train.log``, losses, evals never.
* ``eval_steps`` is the scored grid T_c (the checkpoints of the ground truth), which is not always the grid implied
  by ``eval_interval``/``total_steps`` (e.g. nanochat logs every 10 steps; Marin's last checkpoint can sit a few
  steps before ``total_steps``). Predictors must use it.
"""

from __future__ import annotations

import copy
import json
import secrets
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..schema import RunConfig, RunPrediction
from .v1 import Target

CONFIG_ALLOW = ("model", "optimizer", "data", "schedule", "eval_interval", "precision", "hardware", "dp_size",
                "tp_size", "n_params", "n_params_nonembed", "n_params_total", "eval_every_tokens", "code_repo",
                "code_commit", "code_kind", "init", "notes_public")
# keys dropped inside nested dicts (``name`` is NOT dropped: optimizer.name is a recipe field)
NESTED_DROP = ("seed", "run_id", "wandb", "wandb_id", "wandb_run", "run_name", "path", "output_dir",
               "checkpoint", "log", "logs")
FILES_ALLOW = ("model.py", "optimizer.py")


def _strip(v):
    """Recursively drop identifier-like keys (seed, run ids, wandb, paths) at any depth, inside lists too."""
    if isinstance(v, dict):
        return {kk: _strip(vv) for kk, vv in v.items() if kk.lower() not in NESTED_DROP and "seed" not in kk.lower()}
    if isinstance(v, list):
        return [_strip(x) for x in v]
    return copy.deepcopy(v)


def sanitize_config(cfg: dict) -> dict:
    return {k: _strip(cfg[k]) for k in CONFIG_ALLOW if k in cfg}


def build_requests(run_dirs: dict[str, Path], targets: dict[str, Target], out_dir: Path,
                   rng_bytes: int = 8) -> dict[str, str]:
    """Write ``requests.jsonl`` for the configs in ``targets``; returns the private map request_id -> config_id.

    ``run_dirs`` maps config_id -> a run directory holding config.json (+ model.py / optimizer.py); for 2-seed test
    configs either seed's directory works (config and code are identical up to the seed).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    lines = []
    for cid in sorted(targets):
        d = Path(run_dirs[cid])
        with open(d / "config.json") as f:
            cfg = json.load(f)
        files = {}
        for fn in FILES_ALLOW:
            if (d / fn).exists():
                files[fn] = (d / fn).read_text()
        rid = "q_" + secrets.token_hex(rng_bytes)
        while rid in mapping:
            rid = "q_" + secrets.token_hex(rng_bytes)
        mapping[rid] = cid
        lines.append(json.dumps({"request_id": rid, "family": targets[cid].family, "config": sanitize_config(cfg),
                                 "files": files, "eval_steps": list(targets[cid].steps)}))
    # shuffle order so position does not leak the private sort order
    order = list(range(len(lines)))
    secrets.SystemRandom().shuffle(order)
    (out_dir / "requests.jsonl").write_text("\n".join(lines[i] for i in order) + "\n")
    return mapping


def load_requests(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# ── predicting on an explicit grid with the existing RunConfig-based baselines ──

def config_with_steps(cfg: RunConfig, steps: Iterable[int], run_id: Optional[str] = None) -> RunConfig:
    """Copy of ``cfg`` whose ``eval_steps`` is exactly ``steps`` (baselines predict at ``eval_steps``)."""
    c = copy.deepcopy(cfg)
    c.eval_step_list = sorted(int(s) for s in steps)
    if run_id is not None:
        c.run_id = run_id
    return c


def request_to_config(req: dict) -> RunConfig:
    d = dict(req["config"])
    d["run_id"] = req["request_id"]
    return config_with_steps(RunConfig.from_dict(d), req["eval_steps"])


def predictions_on_grid(predict_batch: Callable[[list[RunConfig]], list[RunPrediction]],
                        configs: list[RunConfig]) -> dict[str, dict[int, float]]:
    """Run a baseline and return {run_id: {step: value}} restricted to each config's requested grid."""
    preds = predict_batch(configs)
    out = {}
    for c, p in zip(configs, preds):
        assert p.run_id == c.run_id, (p.run_id, c.run_id)
        out[c.run_id] = {int(s): float(p.predictions[s]) for s in c.eval_steps if s in p.predictions}
    return out
