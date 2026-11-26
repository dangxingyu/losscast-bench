"""Freeze a synthetic hidden test set, score against it, and check tamper detection."""

import json

import numpy as np
import pytest

from losscast_bench.evaluation import score, targets_from_manifest
from losscast_bench.evaluation.fleet import check_run, freeze_manifest


def _run(root, fam, cid, seed, noise, total=1000, split="hidden", offset=0.0, extra=None):
    rid = f"lcv1_{fam}_x_{cid[:6]}_s{seed}"
    d = root / rid
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed * 1000 + hash(cid) % 1000)
    steps = list(range(0, total + 1, 50))
    losses = {str(s): float(3.0 + 5 * (s + 50) ** -0.5 + offset + rng.normal(0, noise)) for s in steps}
    cfg = {"run_id": rid, "family": fam, "config_id": cid, "seed": seed,
           "model": {"n_layers": 2, "d_model": 64}, "optimizer": {"name": "adamw", "lr": 1e-3},
           "data": {"tokens_total": 1e9}, "schedule": {"total_steps": total}, "n_params": 1, "n_params_nonembed": 1,
           "code_commit": "abc", "eval_every_tokens": 1}
    cfg.update(extra or {})
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "losses.json").write_text(json.dumps(losses))
    (d / "meta.json").write_text(json.dumps({"family": fam, "config_id": cid, "seed": seed, "split": split}))
    (d / "model.py").write_text("# model\n")
    return d


def test_freeze_score_and_tamper(tmp_path):
    root = tmp_path / "private"
    for i in range(6):
        for s in (1, 2):
            _run(root, "A-TEST", f"cfg{i:03d}aaaaaa", s, noise=0.01)
    _run(root, "A-TEST", "lonely000000", 1, 0.01)                         # one seed -> dropped
    _run(root, "B-OPT", "diffcfg00000", 1, 0.01)
    _run(root, "B-OPT", "diffcfg00000", 2, 0.01, extra={"optimizer": {"name": "adamw", "lr": 2e-3}})  # -> dropped
    _run(root, "A-TEST", "pub000000000", 1, 0.01, split="public")          # public -> ignored
    rep = freeze_manifest([root], tmp_path / "test_v1", "v1.0-test")
    assert rep["summary"]["configs_kept"] == 6 and rep["summary"]["configs_dropped"] == 2
    targets, man = targets_from_manifest(tmp_path / "test_v1" / "manifest.json")
    assert all(t.n_seeds == 2 for t in targets.values())
    preds = {c: {s: float(np.mean([sd[s] for sd in t.seeds])) for s in t.steps} for c, t in targets.items()}
    parts = {c["config_id"]: c["part"] for c in man["configs"]}
    r = score(preds, targets, n_boot=50, groups=parts)
    assert r["families"]["A-TEST"]["metrics"]["cmae"] == pytest.approx(0, abs=1e-12)
    assert r["groups"]["A"]["families"] == ["A-TEST"]
    assert r["families"]["A-TEST"]["metrics"]["floor_cmae"] > 0.003  # noise 0.01 -> E|y1-y2|/2 ~ 0.0056
    # tamper with one frozen losses file -> loading fails closed
    p = next((tmp_path / "test_v1" / "runs").glob("*/losses.json"))
    d = json.loads(p.read_text()); d["0"] += 0.001; p.write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match="hash mismatch"):
        targets_from_manifest(tmp_path / "test_v1" / "manifest.json")
    d["0"] -= 0.001; p.write_text(json.dumps(d))  # restore -> loads again
    targets_from_manifest(tmp_path / "test_v1" / "manifest.json")
    mp = next((tmp_path / "test_v1" / "runs").glob("*/model.py"))
    mp.write_text("# tampered\n")
    with pytest.raises(RuntimeError, match="model.py hash mismatch"):
        targets_from_manifest(tmp_path / "test_v1" / "manifest.json")
    with pytest.raises(FileExistsError):
        freeze_manifest([root], tmp_path / "test_v1", "v1.0-test")


def test_check_run_errors(tmp_path):
    d = _run(tmp_path, "A-TEST", "c00000000000", 1, 0.0, total=1000)
    assert check_run(d)[0] == []
    L = json.loads((d / "losses.json").read_text()); L.pop("1000"); L["950"] = float("nan")
    (d / "losses.json").write_text(json.dumps(L))
    errs = " ".join(check_run(d)[0])
    assert "non-finite" in errs and "final eval step" in errs


def test_public_split_pairs_seeds(tmp_path):
    from losscast_bench.evaluation import collapse_run_predictions, targets_from_split
    split = tmp_path / "data" / "val"
    for s in (1, 2):
        _run(split, "gpu-steplaw", "pair00000000", s, noise=0.01, split="public")
    _run(split, "gpu-steplaw", "solo00000000", 1, noise=0.01, split="public")
    t1 = targets_from_split("val", tmp_path / "data")
    assert len(t1) == 3 and all(t.family == "gpu-steplaw" for t in t1.values())
    t2 = targets_from_split("val", tmp_path / "data", pair_seeds=True)
    assert sorted(len(t.seeds) for t in t2.values()) == [1, 2]
    preds = {k: {s: 3.0 for s in t.steps} for k, t in t1.items()}
    coll = collapse_run_predictions(preds, t2)
    r = score(coll, t2, n_boot=0)
    assert r["families"]["gpu-steplaw"]["n_with_floor"] == 1


def test_server_rate_limit(tmp_path):
    import datetime as dt
    from losscast_bench.evaluation.server import _check_rate_limit
    meta = {"name": "x", "authors": ["a", "b"]}
    log = tmp_path / "submissions.log"
    t = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log.write_text(json.dumps({"t": t, "submitter": "a|b", "targets": "public:val"}) + "\n")
    _check_rate_limit(tmp_path, meta)  # val runs do not count
    with open(log, "a") as f:
        f.write(json.dumps({"t": t, "submitter": "a|b", "targets": "test:v1.0"}) + "\n")
    with pytest.raises(PermissionError):
        _check_rate_limit(tmp_path, meta)
    _check_rate_limit(tmp_path, {"name": "y", "authors": ["c"]})
