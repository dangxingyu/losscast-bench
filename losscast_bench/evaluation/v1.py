"""LossCast-Bench v1 scorer (EVAL_SPEC section 3).

Everything here is numpy-only and CPU-light.

Terms
-----
config ``c``      one recipe; on test it has 2 seeds, on val usually 1.
family ``f``      group of configs that are aggregated together (test families, or val sources).
T_c               every checkpoint step of config c (identical across seeds); the prediction grid.
T*_c              ``{t in T_c : t >= 0.1 * total_steps_c}``  (the last 90% of training).
target            ``ybar_c(t)`` = mean over seeds.

Per config:   e_c  = mean_{T*} |p - ybar|          (curve error, primary)
              eF_c = |p(t_F) - ybar(t_F)|           (final error)
              h_c  = mean_{T*} huber_0.01(p - ybar)
              n_c  = mean_{T*} |y1 - y2| / 2        (curve floor, 2-seed configs only)
              nF_c = |y1(t_F) - y2(t_F)| / 2        (final floor)
Per family (each config weighs 1): CMAE, FMAE, FRMSE, Frho (Spearman), Huber, floors, excess, CMAE_all
(diagnostic, all checkpoints), legacy pooled all-points Huber.
Macro: mean over families with equal weight.

Fail-closed: ``validate_predictions`` raises ``SubmissionError`` unless the submission has exactly the requested
config ids, and for each exactly the steps of T_c, each a finite positive real number. There is no partial
credit and no "evaluate what overlaps".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

HUBER_DELTA = 0.01
TAIL_FRACTION = 0.1  # T* starts at 10% of total_steps
FLAG_FINAL_GAP = 0.1  # EVAL_SPEC 2.3: seed pairs further apart than this at the final step are flagged
METRICS = ("cmae", "fmae", "frmse", "frho", "huber", "cmae_all", "pooled_huber")
FLOOR_METRICS = ("floor_cmae", "floor_fmae", "floor_frho")


class SubmissionError(ValueError):
    """Raised when a submission is not scorable. ``errors`` holds every problem found."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        head = "; ".join(self.errors[:5])
        more = f" (+{len(self.errors) - 5} more)" if len(self.errors) > 5 else ""
        super().__init__(f"submission rejected: {len(self.errors)} error(s): {head}{more}")


@dataclass
class Target:
    """Ground truth for one config."""

    config_id: str
    family: str
    total_steps: int
    seeds: list[dict[int, float]]  # one dict step -> loss per seed (1 or 2 seeds)
    steps: list[int] = field(default_factory=list)  # T_c; filled from seeds if empty

    def __post_init__(self):
        if not self.seeds:
            raise ValueError(f"{self.config_id}: no seeds")
        common = set(self.seeds[0])
        for s in self.seeds[1:]:
            common &= set(s)
        if not self.steps:
            self.steps = sorted(common)
        else:
            self.steps = sorted(int(s) for s in self.steps)
            missing = set(self.steps) - common
            if missing:
                raise ValueError(f"{self.config_id}: seeds lack steps {sorted(missing)[:5]}")
        if not self.steps:
            raise ValueError(f"{self.config_id}: empty step grid")
        if self.total_steps is None or self.total_steps <= 0:
            self.total_steps = max(self.steps)

    @property
    def tail_steps(self) -> list[int]:
        thr = TAIL_FRACTION * self.total_steps
        tail = [s for s in self.steps if s >= thr]
        return tail or [max(self.steps)]

    @property
    def unstable(self) -> bool:
        """EVAL_SPEC 2.3: seeds further apart than FLAG_FINAL_GAP at the final checkpoint (one seed blew up).
        The seed mean is then not a meaningful target: the config is excluded from the primary metrics and
        reported in the stability table."""
        if self.n_seeds < 2:
            return False
        fs = max(self.steps)
        vals = [sd[fs] for sd in self.seeds]
        return (max(vals) - min(vals)) > FLAG_FINAL_GAP

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)

    def mean_curve(self, steps: Iterable[int]) -> np.ndarray:
        steps = list(steps)
        return np.mean([[sd[s] for s in steps] for sd in self.seeds], axis=0)


# ── loading / validation ─────────────────────────────────────────────────────

def _parse_step(k) -> int:
    if isinstance(k, bool):
        raise ValueError(f"bad step key {k!r}")
    if isinstance(k, int):
        return k
    if isinstance(k, str) and k.strip().lstrip("-").isdigit() and k.strip() == k:
        return int(k)
    raise ValueError(f"bad step key {k!r}")


def parse_prediction_file(path_or_obj) -> tuple[dict[str, dict[int, float]], list[str]]:
    """Parse a predictions file strictly. Returns (predictions, errors); never silently drops anything."""
    errors: list[str] = []
    if isinstance(path_or_obj, (str, Path)):
        try:
            with open(path_or_obj) as f:
                obj = json.load(f, parse_constant=lambda c: float(c))  # keep NaN/Infinity so we can reject them
        except Exception as e:  # noqa: BLE001
            return {}, [f"unreadable predictions file: {e}"]
    else:
        obj = path_or_obj
    items = obj if isinstance(obj, list) else (obj.get("runs") if isinstance(obj, dict) else None)
    if not isinstance(items, list):
        return {}, ["predictions must be a list or {'runs': [...]}"]
    preds: dict[str, dict[int, float]] = {}
    for i, it in enumerate(items):
        if not isinstance(it, dict) or "run_id" not in it or "predictions" not in it:
            errors.append(f"item {i}: needs 'run_id' and 'predictions'")
            continue
        rid = it["run_id"]
        if not isinstance(rid, str):
            errors.append(f"item {i}: run_id must be a string")
            continue
        if rid in preds:
            errors.append(f"duplicate run_id {rid}")
            continue
        raw = it["predictions"]
        if not isinstance(raw, dict):
            errors.append(f"{rid}: 'predictions' must be an object step -> loss")
            continue
        curve: dict[int, float] = {}
        for k, v in raw.items():
            try:
                s = _parse_step(k)
            except ValueError as e:
                errors.append(f"{rid}: {e}")
                continue
            if s in curve:
                errors.append(f"{rid}: duplicate step {s}")
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(f"{rid} step {s}: non-numeric value {v!r}")
                continue
            try:
                curve[s] = float(v)
            except (OverflowError, ValueError):
                errors.append(f"{rid} step {s}: value not representable as a float")
        preds[rid] = curve
    return preds, errors


def validate_predictions(preds: dict[str, dict[int, float]], targets: dict[str, Target],
                         parse_errors: Optional[list[str]] = None, max_loss: float = 100.0) -> None:
    """Fail-closed check of a parsed submission against the requested grid. Raises SubmissionError."""
    errors = list(parse_errors or [])
    want, got = set(targets), set(preds)
    if want - got:
        errors.append(f"missing {len(want - got)} config(s): {sorted(want - got)[:5]}")
    if got - want:
        errors.append(f"{len(got - want)} unknown config id(s): {sorted(got - want)[:5]}")
    for cid in sorted(want & got):
        steps = set(targets[cid].steps)
        p = preds[cid]
        miss, extra = steps - set(p), set(p) - steps
        if miss:
            errors.append(f"{cid}: missing {len(miss)} step(s): {sorted(miss)[:5]}")
        if extra:
            errors.append(f"{cid}: {len(extra)} step(s) not in the requested grid: {sorted(extra)[:5]}")
        for s in sorted(steps & set(p)):
            v = p[s]
            if not math.isfinite(v):
                errors.append(f"{cid} step {s}: non-finite value {v}")
            elif v <= 0:
                errors.append(f"{cid} step {s}: non-positive value {v}")
            elif v > max_loss:
                errors.append(f"{cid} step {s}: value {v} > {max_loss}")
    if errors:
        raise SubmissionError(errors)


# ── per-config errors ───────────────────────────────────────────────────────

def _huber(d: np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray:
    a = np.abs(d)
    return np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


@dataclass
class ConfigScore:
    config_id: str
    family: str
    e: float          # curve MAE over T*
    eF: float         # |final error|
    h: float          # Huber over T*
    e_all: float      # curve MAE over all of T_c (diagnostic)
    pF: float         # predicted final
    yF: float         # target final (seed mean)
    sum_h_all: float  # sum of Huber over all points (for the legacy pooled column)
    n_all: int
    n: Optional[float] = None    # curve floor (2 seeds only)
    nF: Optional[float] = None   # final floor
    y1F: Optional[float] = None
    y2F: Optional[float] = None


def score_config(pred: dict[int, float], t: Target, delta: float = HUBER_DELTA) -> ConfigScore:
    tail = t.tail_steps
    p_tail = np.array([pred[s] for s in tail])
    y_tail = t.mean_curve(tail)
    p_all = np.array([pred[s] for s in t.steps])
    y_all = t.mean_curve(t.steps)
    fs = max(t.steps)
    cs = ConfigScore(
        config_id=t.config_id, family=t.family,
        e=float(np.mean(np.abs(p_tail - y_tail))),
        eF=float(abs(pred[fs] - y_all[-1])),
        h=float(np.mean(_huber(p_tail - y_tail, delta))),
        e_all=float(np.mean(np.abs(p_all - y_all))),
        pF=float(pred[fs]), yF=float(y_all[-1]),
        sum_h_all=float(np.sum(_huber(p_all - y_all, delta))), n_all=len(t.steps),
    )
    if t.n_seeds == 2:
        a, b = t.seeds
        cs.n = float(np.mean([abs(a[s] - b[s]) / 2 for s in tail]))
        cs.nF = abs(a[fs] - b[fs]) / 2
        cs.y1F, cs.y2F = a[fs], b[fs]
    return cs


# ── aggregation ─────────────────────────────────────────────────────────────

def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        # average ties
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=r)
        return sums[inv] / cnt[inv]

    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def _pred_rho(p, y) -> float:
    """Spearman of predictions vs truth. Constant predictions carry no ranking information and score 0 (not NaN,
    which the macro would skip; that would let a predictor drop a family from the rho average)."""
    r = spearman(p, y)
    if not np.isfinite(r) and len(p) >= 2 and np.ptp(np.asarray(p, float)) == 0 and np.ptp(np.asarray(y, float)) > 0:
        return 0.0
    return r


class _FamilyArrays:
    """Column arrays for one family, so the bootstrap can index them quickly."""

    def __init__(self, scores: list[ConfigScore]):
        self.ids = [s.config_id for s in scores]
        g = lambda k: np.array([getattr(s, k) for s in scores], float)  # noqa: E731
        self.e, self.eF, self.h, self.e_all = g("e"), g("eF"), g("h"), g("e_all")
        self.pF, self.yF = g("pF"), g("yF")
        self.sum_h_all, self.n_all = g("sum_h_all"), g("n_all")
        self.has_floor = np.array([s.n is not None for s in scores])
        f = lambda k: np.array([getattr(s, k) if getattr(s, k) is not None else np.nan for s in scores], float)  # noqa: E731
        self.n, self.nF, self.y1F, self.y2F = f("n"), f("nF"), f("y1F"), f("y2F")

    def metrics(self, idx: Optional[np.ndarray] = None) -> dict:
        if idx is None:
            idx = np.arange(len(self.ids))
        out = {
            "cmae": float(self.e[idx].mean()),
            "fmae": float(self.eF[idx].mean()),
            "frmse": float(np.sqrt((self.eF[idx] ** 2).mean())),
            "frho": _pred_rho(self.pF[idx], self.yF[idx]),
            "huber": float(self.h[idx].mean()),
            "cmae_all": float(self.e_all[idx].mean()),
            "pooled_huber": float(self.sum_h_all[idx].sum() / self.n_all[idx].sum()),
        }
        fl = idx[self.has_floor[idx]]
        if len(fl):
            out["floor_cmae"] = float(self.n[fl].mean())
            out["floor_fmae"] = float(self.nF[fl].mean())
            out["floor_frho"] = spearman(self.y1F[fl], self.y2F[fl])
            out["excess_cmae"] = out["cmae"] - out["floor_cmae"]
            out["excess_fmae"] = out["fmae"] - out["floor_fmae"]

        return out


def _macro(fam_metrics: dict[str, dict]) -> dict:
    keys = set.intersection(*(set(m) for m in fam_metrics.values())) if fam_metrics else set()
    out = {}
    for k in sorted(keys):
        v = np.array([m[k] for m in fam_metrics.values()], float)
        out[k] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else float("nan")
    return out


def _group(scores: list[ConfigScore]) -> dict[str, _FamilyArrays]:
    fams: dict[str, list[ConfigScore]] = {}
    for s in scores:
        fams.setdefault(s.family, []).append(s)
    return {f: _FamilyArrays(v) for f, v in sorted(fams.items())}


def _ci(samples: np.ndarray, level: float = 0.95) -> list[float]:
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))]


def score(preds: dict[str, dict[int, float]], targets: dict[str, Target], *, n_boot: int = 2000, seed: int = 0,
          parse_errors: Optional[list[str]] = None, delta: float = HUBER_DELTA,
          groups: Optional[dict[str, str]] = None) -> dict:
    """Validate (fail-closed) and score. Returns a JSON-serializable dict with family and macro metrics + CIs.

    ``groups`` optionally maps config_id -> group label (e.g. part "A"/"B"); a macro is reported per group too.
    """
    validate_predictions(preds, targets, parse_errors)  # fail-closed over ALL requested configs
    unstable = sorted(c for c in targets if targets[c].unstable)
    stability = _stability_table(preds, targets, unstable)
    targets = {c: t for c, t in targets.items() if c not in set(unstable)}
    if not targets:
        return {"n_configs": 0, "n_unstable": len(unstable), "families": {}, "macro": {}, "stability": stability,
                "per_config": []}
    scores = [score_config(preds[c], targets[c], delta) for c in sorted(targets)]
    fams = _group(scores)
    fam_metrics = {f: a.metrics() for f, a in fams.items()}
    rng = np.random.default_rng(seed)
    boot_f = {f: {k: [] for k in fam_metrics[f]} for f in fams}
    boot_macro: dict[str, list] = {k: [] for k in _macro(fam_metrics)}
    group_fams = {}
    if groups:
        for g in sorted(set(groups.values())):
            group_fams[g] = sorted({targets[c].family for c in targets if groups.get(c) == g})
    boot_groups = {g: {k: [] for k in _macro({f: fam_metrics[f] for f in fs})} for g, fs in group_fams.items()}
    for _ in range(n_boot):
        fm = {}
        for f, a in fams.items():
            idx = rng.integers(0, len(a.ids), len(a.ids))
            fm[f] = a.metrics(idx)
            for k in boot_f[f]:
                boot_f[f][k].append(fm[f].get(k, np.nan))
        mac = _macro(fm)
        for k in boot_macro:
            boot_macro[k].append(mac.get(k, np.nan))
        for g, fs in group_fams.items():
            gm = _macro({f: fm[f] for f in fs})
            for k in boot_groups[g]:
                boot_groups[g][k].append(gm.get(k, np.nan))
    out = {"n_configs": len(scores), "n_unstable": len(unstable), "families": {}, "macro": {},
           "stability": stability}
    for f, m in fam_metrics.items():
        a = fams[f]
        out["families"][f] = {
            "n_configs": len(a.ids), "n_with_floor": int(a.has_floor.sum()),
            "metrics": m,
            "ci95": {k: _ci(np.array(v)) for k, v in boot_f[f].items()} if n_boot else {},
        }
    mac = _macro(fam_metrics)
    out["macro"] = {"metrics": mac,
                    "ci95": {k: _ci(np.array(v)) for k, v in boot_macro.items()} if n_boot else {}}
    if groups:
        out["groups"] = {}
        for g, fs in group_fams.items():
            out["groups"][g] = {"families": fs, "metrics": _macro({f: fam_metrics[f] for f in fs}),
                                "ci95": {k: _ci(np.array(v)) for k, v in boot_groups[g].items()} if n_boot else {}}
    out["per_config"] = [s.__dict__ for s in scores]  # private; strip before publishing
    out["per_config_unstable"] = stability.pop("_rows")  # private
    return out


def _stability_table(preds, targets, unstable: list[str]) -> dict:
    """Per family: number of unstable configs and the predictor's curve error (last 90%) against each seed,
    summarized as the mean over unstable configs of the error vs the nearer and vs the farther seed."""
    rows, fams = [], {}
    for c in unstable:
        t = targets[c]
        p = np.array([preds[c][s] for s in t.tail_steps])
        errs = sorted(float(np.mean(np.abs(p - np.array([sd[s] for s in t.tail_steps])))) for sd in t.seeds)
        rows.append({"config_id": c, "family": t.family, "cmae_vs_seeds": errs})
        fams.setdefault(t.family, []).append(errs)
    out = {f: {"n_unstable": len(v), "cmae_vs_nearer_seed": float(np.mean([e[0] for e in v])),
               "cmae_vs_farther_seed": float(np.mean([e[-1] for e in v]))} for f, v in fams.items()}
    out["_rows"] = rows
    return out


def paired_compare(preds_a: dict, preds_b: dict, targets: dict[str, Target], *, n_boot: int = 2000, seed: int = 0,
                   metrics: Iterable[str] = ("cmae", "fmae", "frho", "huber"),
                   parse_errors_a: Optional[list[str]] = None, parse_errors_b: Optional[list[str]] = None) -> dict:
    """Paired stratified bootstrap of metric(A) - metric(B) on the same configs (both must validate).

    Lower is better for every metric except frho. ``verdict`` says which is better only if the 95% CI excludes 0.
    """
    validate_predictions(preds_a, targets, parse_errors_a)
    validate_predictions(preds_b, targets, parse_errors_b)
    ids = sorted(targets)
    fa = _group([score_config(preds_a[c], targets[c]) for c in ids])
    fb = _group([score_config(preds_b[c], targets[c]) for c in ids])
    metrics = list(metrics)

    def macro_diff(idx_by_f):
        mfa = {f: fa[f].metrics(idx_by_f.get(f)) for f in fa}
        mfb = {f: fb[f].metrics(idx_by_f.get(f)) for f in fb}
        ma, mb = _macro(mfa), _macro(mfb)
        return ({k: ma[k] - mb[k] for k in metrics},
                {f: {k: mfa[f][k] - mfb[f][k] for k in metrics} for f in fa})

    point_macro, point_fam = macro_diff({})
    rng = np.random.default_rng(seed)
    bm = {k: [] for k in metrics}
    bf = {f: {k: [] for k in metrics} for f in fa}
    for _ in range(n_boot):
        idx = {f: rng.integers(0, len(a.ids), len(a.ids)) for f, a in fa.items()}
        dm, dfam = macro_diff(idx)
        for k in metrics:
            bm[k].append(dm[k])
            for f in fa:
                bf[f][k].append(dfam[f][k])

    def verdict(k, ci):
        lo, hi = ci
        better_if_negative = k != "frho"
        if lo > 0:
            return "B better" if better_if_negative else "A better"
        if hi < 0:
            return "A better" if better_if_negative else "B better"
        return "not distinguishable"

    out = {"macro": {}, "families": {}}
    for k in metrics:
        ci = _ci(np.array(bm[k]))
        out["macro"][k] = {"diff": point_macro[k], "ci95": ci, "verdict": verdict(k, ci)}
    for f in fa:
        out["families"][f] = {}
        for k in metrics:
            ci = _ci(np.array(bf[f][k]))
            out["families"][f][k] = {"diff": point_fam[f][k], "ci95": ci, "verdict": verdict(k, ci)}
    return out


MIN_PUBLIC_FAMILY = 5


def _nan_to_none(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan_to_none(v) for v in x]
    return x


def public_result(result: dict, min_family: int = MIN_PUBLIC_FAMILY) -> dict:
    """Family-level aggregates only (what the eval server may release).

    Per-config rows are dropped. Families with fewer than ``min_family`` configs are suppressed (their point
    metrics and bootstrap CI endpoints would reveal per-config errors); macros are released only if no family was
    suppressed. Non-finite numbers become null so the file is strict JSON."""
    r = json.loads(json.dumps({k: v for k, v in result.items() if k not in ("per_config", "per_config_unstable")},
                              default=float))
    for f, v in (r.get("stability") or {}).items():
        if v.get("n_unstable", 0) < min_family:
            r["stability"][f] = {"n_unstable": v["n_unstable"], "suppressed": f"fewer than {min_family} configs"}
    small = [f for f, v in r.get("families", {}).items() if v.get("n_configs", 0) < min_family]
    for f in small:
        r["families"][f] = {"n_configs": r["families"][f]["n_configs"],
                            "suppressed": f"fewer than {min_family} configs"}
    if small:
        r["macro"] = {"suppressed": f"families with fewer than {min_family} configs: {sorted(small)}"}
        if "groups" in r:
            r["groups"] = {g: {"families": v["families"], "suppressed": "contains a suppressed family"}
                           if set(v["families"]) & set(small) else v for g, v in r["groups"].items()}
    return _nan_to_none(r)
