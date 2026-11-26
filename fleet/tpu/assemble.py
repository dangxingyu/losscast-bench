"""Assemble standard LossCast run directories (DATA_FLEET section 2) from a TPU run spec + its collected curve.

    python assemble.py SPEC.json CURVE.json OUT_ROOT [--split public|hidden] [--family A-MARIN]

CURVE.json is what `lc_submit.py collect RUN_ID` writes (LOSSCAST_EVAL lines parsed from the Iris job log) or the
run's curve.json from the store. OUT_ROOT is the public output directory or, for hidden runs, a private directory outside the repository.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARIN = Path(os.environ["LOSSCAST_MARIN_CHECKOUT"]) if os.environ.get("LOSSCAST_MARIN_CHECKOUT") else None
OPT_SRC = {"adam": None, "muon": "muon.py", "soap": "soap.py", "kron": "kron.py", "cautious": "cautious.py",
           "mars": "mars.py", "scion": "scion.py", "mini": "adam_mini.py"}
OPT_NAME = {("adam", False): "adamw", ("adam", True): "nadamw"}
MIX = {"dclm": ("dclm_mix", {"dclm_baseline": 3.8, "starcoderdata": 0.25, "proofpile_2": 0.055}),
       "nemotron": ("nemotron_cc_mix", {"nemotron_cc/hq_actual": 0.91351, "nemotron_cc/hq_synth": 2.72,
                    "nemotron_cc/medium_high": 0.82471, "nemotron_cc/medium": 3.38, "nemotron_cc/medium_low": 1.54,
                    "nemotron_cc/low_actual": 0.70123, "nemotron_cc/low_synth": 0.62771, "starcoderdata": 0.25,
                    "proofpile_2": 0.055})}
VOCAB = 128256


def canon(spec):
    keep = {k: spec[k] for k in ("model", "optimizer", "train", "eval_sets") if k in spec}
    keep["train"] = {k: v for k, v in keep["train"].items()
                     if k in ("batch_size", "seq_len", "num_train_steps", "steps_per_eval")}
    keep["pipeline"] = f"levanter-llama/{spec.get('data_mix', 'dclm')}-mix/llama3/paloma"
    return keep


def config_id(spec):
    return hashlib.sha1(json.dumps(canon(spec), sort_keys=True).encode()).hexdigest()[:12]


def n_params(m):
    d, f, L = m["hidden_dim"], m["intermediate_dim"], m["num_layers"]
    ne = L * (4 * d * d + 3 * d * f + 2 * d) + d
    return ne + 2 * VOCAB * d, ne


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("curve")
    ap.add_argument("out_root")
    ap.add_argument("--split", default="public")
    ap.add_argument("--family", default="A-MARIN")
    ap.add_argument("--size", default=None)
    a = ap.parse_args()
    spec, curve = json.loads(Path(a.spec).read_text()), json.loads(Path(a.curve).read_text())
    m, t, o = spec["model"], spec["train"], dict(spec["optimizer"])
    total, nonemb = n_params(m)
    size = a.size or f"{round(nonemb / 1e6 / 10) * 10}m"
    cid = config_id(spec)
    opt_type = o.pop("type")
    opt_name = OPT_NAME.get((opt_type, bool(o.get("nesterov"))), opt_type)
    short = f"{opt_name}-lr{o['learning_rate']:.3g}"
    run_id = f"lcv1_{a.family}_{size}_{short}_{cid[:6]}_s{spec['seed']}"
    bt = t["batch_size"] * t["seq_len"]
    steps = t["num_train_steps"]

    ev = {int(k): v for k, v in curve["eval"].items()}
    primary = {s: v["eval/paloma/c4_en/loss"] for s, v in sorted(ev.items()) if "eval/paloma/c4_en/loss" in v}
    errs = []
    # Levanter logs each eval at the 0-indexed step just completed (255 = after 256 updates). Keys here are
    # optimizer updates completed (s + 1), so tokens = key * batch_tokens and the final key = total_steps.
    # Current Levanter does not evaluate before the first update, so there is no step-0 point (DATA_FLEET 1.3
    # deviation, recorded in meta.notes).
    def upd(s):
        return s + 1
    final_key = max(primary) if primary else None
    if final_key is not None and upd(final_key) != steps:
        errs.append(f"last eval after {upd(final_key)} updates, total_steps {steps}")
    if any(not math.isfinite(v) for v in primary.values()):
        errs.append("non-finite loss")
    losses = {str(upd(s)): round(v, 6) for s, v in primary.items()}
    evals = {"tokens": {k: (int(k) * bt) for k in losses}}
    for s, v in sorted(ev.items()):
        for key, val in v.items():
            mm = re.match(r"eval/(paloma/[^/]+)/loss", key)
            if mm:
                evals.setdefault(mm.group(1), {})[str(upd(s))] = round(val, 6)
    if curve.get("train"):
        evals["train_loss"] = {str(int(k) + 1): round(v, 6) for k, v in curve["train"].items()}

    sched = o.get("lr_schedule", "cosine")
    warm = o.get("warmup", 0)
    warm_steps = int(warm if warm >= 1 else warm * steps)
    decay = o.get("decay")
    config = {
        "run_id": run_id,
        "model": {"arch": "transformer", "n_layers": m["num_layers"], "d_model": m["hidden_dim"],
                  "n_heads": m["num_heads"], "head_dim": m["hidden_dim"] // m["num_heads"],
                  "d_ff": m["intermediate_dim"], "vocab_size": VOCAB, "activation": "swiglu",
                  "norm_type": "rmsnorm", "rope": True, "n_kv_heads": m.get("num_kv_heads", m["num_heads"]),
                  "tied_embeddings": False},
        "optimizer": {"name": opt_name, "lr": o["learning_rate"], "weight_decay": o.get("weight_decay", 0.0),
                      "beta1": o.get("beta1"), "beta2": o.get("beta2"), "eps": o.get("epsilon"),
                      "grad_clip": o.get("max_grad_norm"), "mup": False,
                      **{k: v for k, v in o.items() if k not in ("learning_rate", "weight_decay", "beta1", "beta2",
                         "epsilon", "max_grad_norm", "lr_schedule", "warmup", "min_lr_ratio", "decay", "nesterov")}},
        "data": {"dataset": MIX[spec.get("data_mix", "dclm")][0], "tokenizer": "meta-llama/Meta-Llama-3.1-8B",
                 "seq_len": t["seq_len"], "batch_tokens": bt, "tokens_total": bt * steps,
                 "mix": MIX[spec.get("data_mix", "dclm")][1],
                 "eval_dataset": "c4_en"},
        "schedule": {"lr_schedule": sched, "warmup_steps": warm_steps, "total_steps": steps,
                     "cooldown_steps": int(steps * decay) if decay not in (None, 1, 1.0) else 0,
                     "decay_fraction": decay, "final_lr_ratio": o.get("min_lr_ratio", 0.0)},
        "eval_interval": t["steps_per_eval"],
        "hardware": f"TPU {spec['tpu']}",
        "precision": "bf16 compute, fp32 params",
        "dp_size": None, "tp_size": 1,
        "n_params": total, "n_params_nonembed": nonemb,
        "family": a.family, "config_id": cid, "seed": spec["seed"],
        "eval_every_tokens": t["steps_per_eval"] * bt,
        "code_repo": "github.com/marin-community/marin", "code_commit": curve.get("marin_commit", "7f11f92f2da1dccdce2e05d3dfdb9dc9c3627b78"),
    }
    out = Path(a.out_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "losses.json").write_text(json.dumps(losses, indent=1))
    (out / "evals.json").write_text(json.dumps(evals))
    src = (HERE / "model.py").read_text().replace(
        'MODEL_CONFIG = dict(vocab_size=128256, d_model=1024, n_layers=32, n_heads=16, d_ff=4096,',
        f'MODEL_CONFIG = dict(vocab_size=128256, d_model={m["hidden_dim"]}, n_layers={m["num_layers"]}, '
        f'n_heads={m["num_heads"]}, d_ff={m["intermediate_dim"]},')
    (out / "model.py").write_text(src)
    if OPT_SRC.get(opt_type) or opt_name == "nadamw":
        f = OPT_SRC.get(opt_type) or "config.py"
        if MARIN is None:
            raise SystemExit("set LOSSCAST_MARIN_CHECKOUT (optimizer.py is copied from the Marin checkout that ran)")
        body = (MARIN / "lib/levanter/src/levanter/optim" / f).read_text()
        (out / "optimizer.py").write_text(
            f"# Code that ran (JAX/optax, code_kind for this file: 'ran'): levanter/optim/{f} at marin "
            f"{config['code_commit']}.\n# Config passed: {json.dumps(spec['optimizer'])}\n" + body
            + "\n\n# LossCast: the optimizer config this run used (Levanter field names).\n"
            + f"OPTIMIZER_DEFAULTS = {spec['optimizer']!r}\n")
    meta = {"family": a.family, "config_id": cid, "seed": spec["seed"], "split": a.split,
            "code_repo": config["code_repo"], "code_commit": config["code_commit"], "code_kind": "rewrite",
            "fleet_code": "fleet/tpu/lc_train.py", "hardware": config["hardware"], "spec_run_id": spec["run_id"],
            "store_path": f"$LOSSCAST_GCS_ROOT/{spec.get('split_dir', 'runs')}/{spec['run_id']}/",
            "resumes": curve.get("resumes", []), "errors": errs, "reference": spec.get("reference"),
            "notes": ["step keys = optimizer updates completed; no step-0 eval (Levanter evaluates only after updates)"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(run_id, "errors:", errs, "n_eval:", len(losses))


if __name__ == "__main__":
    main()
