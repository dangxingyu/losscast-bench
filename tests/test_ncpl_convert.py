"""NCPL converter rules that do not need NCPL's data (the field-by-field check is scripts/check_ncpl_converter.py)."""

from losscast_bench.evaluation.ncpl_convert import family_from_request, to_ncpl

BASE = {
    "model": {"n_layers": 13, "d_model": 1280, "n_heads": 10, "d_ff": 9048},
    "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                  "grad_clip": 1.0},
    "data": {"dataset": "dclm", "tokenizer": "EleutherAI/gpt-neox-20b", "eval_dataset": "dclm_heldout",
             "seq_len": 2048, "batch_tokens": 2048 * 128, "tokens_total": 2.0e9},
    "schedule": {"lr_schedule": "cosine", "warmup_steps": 100, "total_steps": 7629, "final_lr_ratio": 0.01},
}


def test_family_from_request():
    assert family_from_request("A-MARIN") == "marin" and family_from_request("gpu-steplaw") == "steplaw"
    assert family_from_request("B-OPT-gpu") is None and family_from_request(None) is None


def test_fleet_steplaw_uses_true_tokens_and_seen_schedules_only():
    conf, ms = to_ncpl(BASE, "steplaw")
    assert conf["data size"] == 2.0 and conf["batch size"] == 128 and ms == 7629
    assert conf["model size"] == 13 * (4 * 1280 ** 2 + 3 * 1280 * 9048) / 1e6
    wsd = dict(BASE, schedule=dict(BASE["schedule"], lr_schedule="wsd"))
    assert to_ncpl(wsd, "steplaw") is None
    assert to_ncpl(BASE) is None  # not guessable from the config alone -> n/a unless the family says steplaw


def test_legacy_steplaw_doubles_tokens():
    legacy = dict(BASE, data=dict(BASE["data"], dataset="openwebtext", tokenizer="gpt2", eval_dataset="train",
                                  seq_len=1024, tokens_total=7.1e9))
    conf, _ = to_ncpl(legacy)
    assert conf["source"] == "steplaw" and conf["data size"] == 14.2
