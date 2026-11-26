"""Tests for the v1 request writer and the explicit-grid helper (CPU-light)."""

import json

from losscast_bench.evaluation import Target
from losscast_bench.evaluation.requests import (
    build_requests, config_with_steps, load_requests, request_to_config, sanitize_config,
)
from losscast_bench.schema import RunConfig

CFG = {
    "run_id": "secret_run_name_lr0.01_seed3", "seed": 3, "wandb_id": "abc",
    "model": {"arch": "transformer", "n_layers": 2, "d_model": 64, "n_heads": 2, "vocab_size": 1000, "init_seed": 7},
    "optimizer": {"name": "adamw", "lr": 0.01, "weight_decay": 0.1},
    "data": {"dataset": "x", "tokenizer": "gpt2", "eval_dataset": "x", "seq_len": 128, "batch_tokens": 4096,
             "tokens_total": 4096000, "data_seed": 1},
    "schedule": {"lr_schedule": "cosine", "warmup_steps": 10, "total_steps": 1000},
    "eval_interval": 500,
}


def test_sanitize_drops_identifiers_keeps_recipe():
    s = sanitize_config(CFG)
    txt = json.dumps(s)
    assert "run_id" not in s and "seed" not in txt and "wandb" not in txt and "secret" not in txt
    assert s["optimizer"]["name"] == "adamw" and s["optimizer"]["lr"] == 0.01


def test_config_with_steps_overrides_grid_only():
    c = RunConfig.from_dict(CFG)
    assert c.eval_steps == [0, 500, 1000]
    c2 = config_with_steps(c, [0, 10, 20, 990])
    assert c2.eval_steps == [0, 10, 20, 990] and c.eval_steps == [0, 500, 1000]


def test_build_requests_opaque(tmp_path):
    rd = tmp_path / "secret_run_name_lr0.01_seed3"
    rd.mkdir()
    (rd / "config.json").write_text(json.dumps(CFG))
    (rd / "losses.json").write_text(json.dumps({"0": 7.0, "10": 5.0, "1000": 3.0}))
    (rd / "train.log").write_text("step 1000 loss 3.0")
    (rd / "model.py").write_text("class M: pass\n")
    t = {"c1": Target("c1", "F", 1000, [{0: 7.0, 10: 5.0, 1000: 3.0}])}
    mapping = build_requests({"c1": rd}, t, tmp_path / "out")
    raw = (tmp_path / "out" / "requests.jsonl").read_text()
    assert "secret" not in raw and "train.log" not in raw and '"c1"' not in raw and "3.0" not in raw.split('"eval_steps"')[0][-50:]
    (req,) = load_requests(tmp_path / "out" / "requests.jsonl")
    assert mapping[req["request_id"]] == "c1" and req["eval_steps"] == [0, 10, 1000]
    assert set(req["files"]) == {"model.py"}
    cfg = request_to_config(req)
    assert cfg.run_id == req["request_id"] and cfg.eval_steps == [0, 10, 1000]


def test_sanitize_keeps_size_fields_needed_by_converters():
    c = dict(CFG, n_params=1, n_params_nonembed=2, n_params_total=3, config_id="abc123", family="A-X")
    s = sanitize_config(c)
    assert s["n_params_nonembed"] == 2 and s["n_params_total"] == 3
    assert "config_id" not in s and "family" not in s


def test_sanitize_strips_deep_identifiers():
    c = dict(CFG, optimizer={"name": "adamw", "extra": {"seed": 5, "inner": [{"run_id": "x", "lr": 1}]}})
    s = sanitize_config(c)
    assert s["optimizer"]["extra"] == {"inner": [{"lr": 1}]}
