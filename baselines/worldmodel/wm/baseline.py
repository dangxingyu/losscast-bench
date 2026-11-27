"""Chinchilla-style curve baseline L(N, D_t) = a N^-alpha + b D_t^-beta + c, per family (rung 3).

D_t = tokens seen at step t (final tokens x t / total_steps), floored at 5% of the final tokens so the baseline stays
finite and moderate in the first checkpoints. NCPL families use NCPL's published constants (their per-source fit).
Other families: exponents fixed to Hoffmann et al. (alpha 0.34, beta 0.28) and (a, b, c) fit by non-negative least
squares on train checkpoints in the last 90% of each run (each run weighted equally). A free-exponent fit was tried
first and degenerated (a -> 0, i.e. no size dependence, when the fit split has one size per family; JOURNAL 00:55).
"""
import numpy as np
from scipy.optimize import nnls
from wm.data import NCPL_CHIN, nd_of

ALPHA, BETA, DFLOOR = 0.34, 0.28, 0.05


def _T(r):
    return max(int(r["config"]["schedule"].get("total_steps") or 0), max(r["losses"]) if r.get("losses") else 0)


class CurveBaseline:
    def fit(self, runs):
        self.P = {k: dict(v) for k, v in NCPL_CHIN.items()}
        for f in sorted({r["family"] for r in runs} - set(self.P)):
            X, y, w = [], [], []
            for r in runs:
                if r["family"] != f:
                    continue
                n, d = nd_of(r)
                T = _T(r)
                st = [s for s in sorted(r["losses"]) if s >= 0.1 * T]
                if not st or r["losses"][st[-1]] > 8:
                    continue
                st = st[:: max(1, len(st) // 20)]
                for s in st:
                    X.append([n ** -ALPHA, max(d * s / T, DFLOOR * d) ** -BETA, 1.0]); y.append(r["losses"][s])
                    w.append(1 / len(st))
            X, y, w = np.array(X), np.array(y), np.sqrt(np.array(w))
            coef, _ = nnls(X * w[:, None], y * w)
            self.P[f] = dict(a=float(coef[0]), alpha=ALPHA, b=float(coef[1]), beta=BETA, c=float(coef[2]),
                             rmse=float(np.sqrt(np.mean((X @ coef - y) ** 2))))
        return self

    def value(self, r, s):
        p = self.P[r["family"]]
        n, d = nd_of(r)
        dt = max(d * s / _T(r), DFLOOR * d)
        return p["a"] * n ** (-p["alpha"]) + p["b"] * dt ** (-p["beta"]) + p["c"]

    def fn(self, r):
        return lambda s: self.value(r, s)
