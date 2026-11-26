"""Tests for the v1 fail-closed scorer (EVAL_SPEC section 3)."""

import math

import numpy as np
import pytest

from losscast_bench.evaluation import (
    SubmissionError, Target, paired_compare, parse_prediction_file, score, score_config, spearman,
    validate_predictions,
)


def _curve(steps, a=2.5, b=3.0, c=0.4):
    return {s: a + b * (s + 100) ** (-c) for s in steps}


def _targets(n_per_fam=30, fams=("F1", "F2"), sigma=0.0, seeds=2, rng=None):
    rng = rng or np.random.default_rng(0)
    steps = list(range(0, 1001, 100))
    out = {}
    for f in fams:
        for i in range(n_per_fam):
            base = _curve(steps, a=2.0 + 0.02 * i)
            sd = [{s: v + rng.normal(0, sigma) for s, v in base.items()} for _ in range(seeds)]
            cid = f"{f}_{i}"
            out[cid] = Target(config_id=cid, family=f, total_steps=1000, seeds=sd)
    return out


def _perfect(targets):
    return {c: {s: float(np.mean([sd[s] for sd in t.seeds])) for s in t.steps} for c, t in targets.items()}


class TestFailClosed:
    def test_perfect_scores_zero(self):
        t = _targets(5)
        r = score(_perfect(t), t, n_boot=0)
        assert r["macro"]["metrics"]["cmae"] == pytest.approx(0.0, abs=1e-12)
        assert r["macro"]["metrics"]["frho"] == pytest.approx(1.0)

    def test_missing_config_rejected(self):
        t = _targets(5)
        p = _perfect(t)
        p.pop(next(iter(p)))
        with pytest.raises(SubmissionError, match="missing 1 config"):
            score(p, t, n_boot=0)

    def test_extra_config_rejected(self):
        t = _targets(5)
        p = _perfect(t)
        p["bogus"] = {0: 3.0}
        with pytest.raises(SubmissionError, match="unknown config"):
            validate_predictions(p, t)

    def test_missing_step_rejected_even_in_first_10pct(self):
        t = _targets(5)
        p = _perfect(t)
        cid = next(iter(p))
        del p[cid][0]  # step 0 is outside T* but inside T_c: still required
        with pytest.raises(SubmissionError, match="missing 1 step"):
            validate_predictions(p, t)

    def test_extra_step_rejected(self):
        t = _targets(5)
        p = _perfect(t)
        p[next(iter(p))][50] = 3.0
        with pytest.raises(SubmissionError, match="not in the requested grid"):
            validate_predictions(p, t)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0, 1e6])
    def test_bad_values_rejected(self, bad):
        t = _targets(5)
        p = _perfect(t)
        p[next(iter(p))][100] = bad
        with pytest.raises(SubmissionError):
            validate_predictions(p, t)

    def test_parse_rejects_duplicates_nan_strings(self, tmp_path):
        f = tmp_path / "p.json"
        f.write_text('{"runs": [{"run_id": "a", "predictions": {"0": NaN, "1": "3.0", "x": 2}},'
                     ' {"run_id": "a", "predictions": {}}]}')
        preds, errs = parse_prediction_file(f)
        msg = " ".join(errs)
        assert "duplicate run_id a" in msg and "non-numeric" in msg and "bad step key" in msg
        assert math.isnan(preds["a"][0])  # NaN kept so validation rejects it

    def test_parse_errors_block_scoring(self):
        t = _targets(2)
        with pytest.raises(SubmissionError):
            score(_perfect(t), t, parse_errors=["duplicate run_id x"], n_boot=0)


class TestMetrics:
    def test_constant_offset(self):
        t = _targets(10, seeds=1)
        p = {c: {s: v + 0.03 for s, v in curve.items()} for c, curve in _perfect(t).items()}
        r = score(p, t, n_boot=0)
        m = r["macro"]["metrics"]
        assert m["cmae"] == pytest.approx(0.03)
        assert m["fmae"] == pytest.approx(0.03)
        assert m["frmse"] == pytest.approx(0.03)
        assert m["huber"] == pytest.approx(0.01 * (0.03 - 0.005))
        assert "floor_cmae" not in m  # single seed: no floor

    def test_tail_excludes_first_10pct(self):
        t = _targets(3, seeds=1)
        p = _perfect(t)
        for c in p:
            p[c][0] += 1.0  # step 0 < 0.1*1000 -> not in T*
        r = score(p, t, n_boot=0)
        assert r["macro"]["metrics"]["cmae"] == pytest.approx(0.0, abs=1e-12)
        assert r["macro"]["metrics"]["cmae_all"] == pytest.approx(1.0 / 11)

    def test_config_weighting_not_point_weighting(self):
        # Two configs: one with many steps and error 0.1, one with few steps and error 0.0.
        long = Target("long", "F", 1000, [{s: 3.0 for s in range(0, 1001, 10)}])
        short = Target("short", "F", 1000, [{s: 3.0 for s in (0, 500, 1000)}])
        t = {"long": long, "short": short}
        p = {"long": {s: 3.1 for s in long.steps}, "short": {s: 3.0 for s in short.steps}}
        r = score(p, t, n_boot=0)
        assert r["macro"]["metrics"]["cmae"] == pytest.approx(0.05)

    def test_macro_is_equal_weight_over_families(self):
        t = _targets(10, fams=("F1",), seeds=1)
        t.update(_targets(40, fams=("F2",), seeds=1))
        p = _perfect(t)
        for c in p:
            if c.startswith("F1"):
                p[c] = {s: v + 0.04 for s, v in p[c].items()}
        r = score(p, t, n_boot=0)
        assert r["families"]["F1"]["metrics"]["cmae"] == pytest.approx(0.04)
        assert r["macro"]["metrics"]["cmae"] == pytest.approx(0.02)

    def test_floor_recovers_sigma(self):
        # perfect predictor of the TRUE mean vs 2-seed mean target: E|err| = sigma/sqrt(2)*sqrt(2/pi)
        sigma = 0.01
        rng = np.random.default_rng(1)
        t = _targets(400, fams=("F",), sigma=sigma, rng=rng)
        steps = list(range(0, 1001, 100))
        truth = {c: {s: v for s, v in _curve(steps, a=2.0 + 0.02 * int(c.split("_")[1])).items()} for c in t}
        r = score(truth, t, n_boot=0)
        m = r["macro"]["metrics"]
        expected = sigma / math.sqrt(2) * math.sqrt(2 / math.pi)
        assert m["floor_cmae"] == pytest.approx(expected, rel=0.05)
        assert m["cmae"] == pytest.approx(expected, rel=0.05)
        assert abs(m["excess_cmae"]) < 0.1 * expected

    def test_spearman_ties(self):
        assert spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)
        assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


class TestBootstrap:
    def test_ci_contains_point_and_is_deterministic(self):
        t = _targets(30, sigma=0.005)
        rng = np.random.default_rng(3)
        p = {c: {s: v + rng.normal(0, 0.02) for s, v in curve.items()} for c, curve in _perfect(t).items()}
        r1 = score(p, t, n_boot=300, seed=7)
        r2 = score(p, t, n_boot=300, seed=7)
        lo, hi = r1["macro"]["ci95"]["cmae"]
        assert lo <= r1["macro"]["metrics"]["cmae"] <= hi
        assert r1["macro"]["ci95"] == r2["macro"]["ci95"]

    def test_paired_detects_real_difference_and_not_noise(self):
        t = _targets(40, sigma=0.0)
        base = _perfect(t)
        rng = np.random.default_rng(5)
        a = {c: {s: v + rng.normal(0, 0.01) for s, v in cur.items()} for c, cur in base.items()}
        b = {c: {s: v + 0.05 for s, v in cur.items()} for c, cur in a.items()}
        r = paired_compare(a, b, t, n_boot=300)
        assert r["macro"]["cmae"]["verdict"] == "A better"
        # A vs a copy of A with tiny independent jitter: not distinguishable
        a2 = {c: {s: v + rng.normal(0, 1e-5) for s, v in cur.items()} for c, cur in a.items()}
        r2 = paired_compare(a, a2, t, n_boot=300)
        assert r2["macro"]["cmae"]["verdict"] == "not distinguishable"

    def test_score_config_final(self):
        t = Target("x", "F", 100, [{0: 5.0, 100: 3.0}, {0: 5.0, 100: 3.2}])
        cs = score_config({0: 5.0, 100: 3.0}, t)
        assert cs.yF == pytest.approx(3.1) and cs.eF == pytest.approx(0.1) and cs.nF == pytest.approx(0.1)


class TestReviewFixes:
    def test_overflow_rejected(self):
        preds, errs = parse_prediction_file({"runs": [{"run_id": "a", "predictions": {"0": 10 ** 400}}]})
        assert any("not representable" in e for e in errs)

    def test_constant_predictions_get_rho_zero_not_dropped(self):
        t = _targets(10, fams=("F1", "F2"), seeds=1)
        p = _perfect(t)
        for c in p:
            if c.startswith("F2"):
                p[c] = {s: 3.0 for s in p[c]}
        r = score(p, t, n_boot=0)
        assert r["families"]["F2"]["metrics"]["frho"] == 0.0
        assert r["macro"]["metrics"]["frho"] == pytest.approx(0.5)

    def test_public_result_suppresses_small_families_and_is_strict_json(self):
        import json as _json
        from losscast_bench.evaluation import public_result
        t = _targets(10, fams=("BIG",), seeds=1)
        t.update(_targets(2, fams=("SMALL",), seeds=1))
        r = public_result(score(_perfect(t), t, n_boot=50))
        assert r["families"]["SMALL"].keys() == {"n_configs", "suppressed"}
        assert "suppressed" in r["macro"] and "per_config" not in r
        _json.dumps(r, allow_nan=False)

    def test_group_cis(self):
        t = _targets(10, fams=("A1", "B1"), seeds=1)
        g = {c: ("A" if c.startswith("A") else "B") for c in t}
        r = score(_perfect(t), t, n_boot=50, groups=g)
        assert "cmae" in r["groups"]["A"]["ci95"]

    def test_paired_compare_fails_closed_on_parse_errors(self):
        t = _targets(5)
        with pytest.raises(SubmissionError):
            paired_compare(_perfect(t), _perfect(t), t, n_boot=10, parse_errors_a=["duplicate run_id x"])


def test_unstable_configs_excluded_and_reported():
    t = _targets(6, fams=("F",), sigma=0.002, rng=np.random.default_rng(2))
    bad = next(iter(t))
    t[bad].seeds[1] = {s: v + 0.5 for s, v in t[bad].seeds[1].items()}  # one seed blew up
    assert t[bad].unstable and sum(x.unstable for x in t.values()) == 1
    p = _perfect(t)
    r = score(p, t, n_boot=0)
    m = r["families"]["F"]["metrics"]
    assert r["n_unstable"] == 1 and r["families"]["F"]["n_configs"] == 5
    assert m["floor_fmae"] < 0.01 and m["cmae"] < 1e-9
    st = r["stability"]["F"]
    assert st["n_unstable"] == 1 and st["cmae_vs_nearer_seed"] == pytest.approx(0.25, abs=0.01)
    p.pop(bad)
    with pytest.raises(SubmissionError):  # still fail-closed on unstable configs
        score(p, t, n_boot=0)
