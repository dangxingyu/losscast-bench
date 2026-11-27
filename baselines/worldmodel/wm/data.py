"""Data for the LLM world model: runs, inputs (prefix token sequences), query steps and residual targets.

A run is rendered as one *prefix* (the recipe: NCPL text, JSON text, optionally code) followed by K query blocks.
Each query block asks for the loss at one eval step. With the block attention mask of ``wm.model`` a query sees the
prefix and itself only, so a packed sequence equals K separate NCPL-style sequences (exact, positions included).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

DATA_DIR = os.environ.get("WM_DATA", "/root/cache/data")
NCPL_CODE = os.environ.get("NCPL_CODE", "/root/cache/ncpl")

# NCPL's per-source Chinchilla terms (generate_dataset.py), in NCPL's units (model size M params, data size B tokens)
NCPL_CHIN = {
    "ncpl_marin": dict(a=3.997941824442712, alpha=0.44174138432888976, b=0.8251456329446542, beta=0.1676451054204669,
                       c=2.2814165287450208),
    "ncpl_steplaw": dict(a=1.85240120191131, alpha=0.12576480455477607, b=0.7308261081070557, beta=0.3337389553968635,
                         c=1.2122888212135527),
}


def load_runs(data_dir: str = DATA_DIR):
    runs = [json.loads(l) for l in open(Path(data_dir) / "runs.jsonl")]
    code = {}
    for l in open(Path(data_dir) / "code.jsonl"):
        x = json.loads(l)
        code[x["h"]] = x["text"]
    for r in runs:
        r["losses"] = {int(k): float(v) for k, v in r["losses"].items()}
    return runs, code


# ---------------------------------------------------------------- size / data features (for Chinchilla baselines)

def nd_of(r):
    """(N in M params, D in B tokens) in NCPL's units for NCPL runs, else non-embedding params and tokens_total."""
    if r.get("ncpl"):
        c = r["ncpl"]["conf"]
        return float(c["model size"]), float(c["data size"])
    cfg = r["config"]
    n = cfg.get("n_params_nonembed") or cfg.get("n_params")
    if n is None:
        m = cfg["model"]
        n = 12 * m["n_layers"] * m["d_model"] ** 2
    d = cfg["data"].get("tokens_total") or cfg["data"]["batch_tokens"] * cfg["schedule"]["total_steps"]
    return float(n) / 1e6, float(d) / 1e9


def chin(p, n, d):
    return p["a"] * n ** (-p["alpha"]) + p["b"] * d ** (-p["beta"]) + p["c"]


def fit_chinchilla(runs):
    """Per-family L(N,D) = a N^-alpha + b D^-beta + c on final losses of the given (train) runs.

    NCPL families keep NCPL's published fit. Other families: exponents fixed to Hoffmann et al. (0.34, 0.28), (a, b, c)
    by non-negative least squares (free exponents degenerate when a family has one size in the fit split).
    """
    from scipy.optimize import nnls
    out = dict(NCPL_CHIN)
    for f in sorted({r["family"] for r in runs} - set(out)):
        rs = [r for r in runs if r["family"] == f and r["losses"][max(r["losses"])] < 8]  # drop diverged runs
        X = np.array([[nd_of(r)[0] ** -0.34, nd_of(r)[1] ** -0.28, 1.0] for r in rs])
        y = np.array([r["losses"][max(r["losses"])] for r in rs])
        coef, _ = nnls(X, y)
        out[f] = dict(a=float(coef[0]), alpha=0.34, b=float(coef[1]), beta=0.28, c=float(coef[2]))
    return out


# ---------------------------------------------------------------- prefix renderers

_DROP_KEYS = {"run_id", "family", "seed", "config_id", "code_commit", "code_repo", "hardware", "dp_size", "tp_size",
              "data_order", "precision"}


def _fmt(v):
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.4g}"
        return f"{v:.6g}"
    return json.dumps(v) if isinstance(v, (dict, list)) else str(v)


# top-level keys an eval-server request keeps (losscast_bench/evaluation/requests.py CONFIG_ALLOW); rendering only
# these makes training inputs identical to what a hidden request can show
CONFIG_ALLOW = ("model", "optimizer", "data", "schedule", "eval_interval", "precision", "hardware", "dp_size",
                "tp_size", "n_params", "n_params_nonembed", "n_params_total", "eval_every_tokens", "code_repo",
                "code_commit", "code_kind", "init", "notes_public")
SANITIZE = os.environ.get("WM_SANITIZE", "1") == "1"


def _sanitized(cfg):
    if not SANITIZE:
        return cfg
    return {k: cfg[k] for k in CONFIG_ALLOW if k in cfg}


def json_text(r) -> str:
    """Compact 'key: value' rendering of config.json (identity fields that encode results/seeds dropped)."""
    cfg = _sanitized(r["config"])
    lines = [f"family: {r['family']}"]

    def walk(d, pre):
        for k, v in d.items():
            if k in _DROP_KEYS:
                continue
            if isinstance(v, dict) and k != "mix":
                walk(v, pre + k + ".")
            else:
                lines.append(f"{pre}{k}: {_fmt(v)}")

    walk(cfg, "")
    n, d = nd_of(r)
    lines.append(f"derived.tokens_per_param: {_fmt(d * 1e3 / max(n, 1e-9))}")
    return "\n".join(lines) + "\n"


_COMMENT = re.compile(r"^\s*#.*$")


def strip_code(text: str, max_chars: int) -> str:
    """Drop full-line comments, blank lines and docstring-only lines; truncate to max_chars."""
    out = []
    in_doc = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('"""') or s.startswith("'''"):
            q = s[:3]
            if not (len(s) > 3 and s.endswith(q) and len(s) >= 6) and not in_doc:
                in_doc = True
                continue
            if in_doc:
                in_doc = False
                continue
            continue
        if in_doc:
            if s.endswith('"""') or s.endswith("'''"):
                in_doc = False
            continue
        if not s or _COMMENT.match(line):
            continue
        out.append(line.rstrip())
    t = "\n".join(out)
    return t[:max_chars]


class Renderer:
    """Builds the prefix (ids, is_number, values) and query blocks for a run.

    mode: 'ncpl' (NCPL's exact tokenization; NCPL families only), 'json' (text of config.json),
          'json+code' (json then model.py / optimizer.py, comment-stripped, truncated).
    query: 'ncpl' -> "frac: <NUM>" + "loss: " (readout at last token), 'tok' -> one query token per step whose numeric
           embedding carries frac (rung 3).
    """

    def __init__(self, tok, mode="ncpl", query="ncpl", code=None, code_chars=12000):
        self.tok, self.mode, self.query, self.code, self.code_chars = tok, mode, query, code or {}, code_chars
        self.FR = tok("frac: ", add_special_tokens=False).input_ids
        self.LO = tok("loss: ", add_special_tokens=False).input_ids
        self.FL = tok("final loss: ", add_special_tokens=False).input_ids
        if mode == "ncpl":
            sys.path.insert(0, os.path.join(NCPL_CODE, "src"))
            import generate_dataset as G  # noqa
            from types import SimpleNamespace
            self.G = G
            self.targs = SimpleNamespace(context=True, number_token_input=True, rescale=True, intermediate=False)
        self._cache = {}

    def prefix(self, r):
        if r["run_id"] in self._cache:
            return self._cache[r["run_id"]]
        if self.mode == "ncpl":
            conf, max_step = r["ncpl"]["conf"], r["ncpl"]["max_step"]
            ex = {"source": conf["source"], "name": r["run_id"], "conf": conf, "max_step": max_step,
                  "final_loss": 0.0, "c4en_steps": [], "c4en_losses": [], "smoothed_loss_steps": [],
                  "smoothed_loss": []}
            tex = self.G.tokenize_example(ex, self.tok, self.targs)[-1]
            ids, msk, val = tex["input_ids"][:-1], tex["is_number_mask"][:-1], tex["number_values_filled"][:-1]
            assert list(ids[-len(self.FL):]) == self.FL
            out = (list(ids[:-len(self.FL)]), list(msk[:-len(self.FL)]), list(val[:-len(self.FL)]))
        elif self.mode == "jsonnum":
            out = self._jsonnum(r)
        else:
            text = json_text(r)
            if self.mode == "json+code":
                for fn in ("model.py", "optimizer.py"):
                    h = r["files"].get(fn)
                    if h:
                        text += f"\n### {fn}\n" + strip_code(self.code[h], self.code_chars) + "\n"
            text += f"max step: {r['config']['schedule']['total_steps']}\n"
            ids = self.tok(text, add_special_tokens=False).input_ids
            out = (ids, [0] * len(ids), [0.0] * len(ids))
        self._cache[r["run_id"]] = out
        return out

    def _jsonnum(self, r):
        """JSON fields as 'key: <NUM>' with value log10|v| (0 -> -12) for every int/float field; text otherwise."""
        ids, isn, vals = [], [], []

        def text(t):
            x = self.tok(t, add_special_tokens=False).input_ids
            ids.extend(x); isn.extend([0] * len(x)); vals.extend([0.0] * len(x))

        def num(v):
            ids.append(0); isn.append(1); vals.append(math.log10(abs(v)) if v else -12.0)

        lines = []

        def walk(d, pre):
            for k, v in d.items():
                if k in _DROP_KEYS:
                    continue
                if isinstance(v, dict) and k != "mix":
                    walk(v, pre + k + ".")
                else:
                    lines.append((pre + k, v))

        walk(_sanitized(r["config"]), "")
        n, d = nd_of(r)
        lines.append(("derived.tokens_per_param", d * 1e3 / max(n, 1e-9)))
        lines.append(("max step", int(r["config"]["schedule"]["total_steps"])))
        text(f"family: {r['family']}\n")
        buf = ""
        for k, v in lines:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                text(buf + f"{k}: "); buf = ""
                num(float(v))
                buf = "\n"
            else:
                buf += f"{k}: {_fmt(v)}\n"
        if buf:
            text(buf)
        return ids, isn, vals

    def max_step(self, r):
        if self.mode == "ncpl":
            return r["ncpl"]["max_step"]
        return int(r["config"]["schedule"]["total_steps"]) or max(r["losses"])

    def qblock(self, frac):
        """(ids, is_number, values) of one query block; prediction is read at its last token."""
        if self.query == "ncpl":
            return (self.FR + [0] + self.LO, [0] * len(self.FR) + [1] + [0] * len(self.LO),
                    [0.0] * len(self.FR) + [frac] + [0.0] * len(self.LO))
        return ([0], [1], [frac])


def train_steps(r, k=16, rng=None, rule="ncpl"):
    """Query steps used for training one run.

    'ncpl': NCPL's rule (all logged steps, stride len//15 when > 15, plus the final step).
    'tail': random k steps from the last 90% (plus final) - matches the metric's support.
    'mix':  random k steps, 3/4 from the last 90% and 1/4 from the first 10% (plus final).
    """
    steps = sorted(r["losses"])
    final = steps[-1]
    if rule == "ncpl":
        inter = steps
        if len(inter) > 15:
            inter = inter[::len(inter) // 15]
        out = sorted(set(inter) | {final})
        return out
    total = max(r["config"]["schedule"]["total_steps"] or final, final)
    tail = [s for s in steps if s >= 0.1 * total]
    head = [s for s in steps if s < 0.1 * total]
    rng = rng or np.random
    if rule == "tail":
        pick = list(rng.choice(tail, min(k - 1, len(tail)), replace=False)) if tail else []
    else:
        kh = min(len(head), max(1, k // 4))
        kt = min(len(tail), k - 1 - kh)
        pick = (list(rng.choice(head, kh, replace=False)) if kh else []) + \
               (list(rng.choice(tail, kt, replace=False)) if kt else [])
    return sorted(set(int(x) for x in pick) | {final})
