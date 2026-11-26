"""Convert a LossCast config.json (dict) to NCPL's input ``conf`` (EVAL_SPEC 4.2).

NCPL (github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law) reads an ordered dict of fields per run
(``processed_data/*_processed_data.json`` -> ``conf``) plus ``max_step``. Its model was trained on two families,
``marin`` and ``steplaw``; other families are "n/a" (never imputed).

The rules below were checked field by field against NCPL's processed data for every public run we have
(see ``scripts/check_ncpl_converter.py``). Where NCPL's numbers do not follow from our config.json alone the rule
reproduces NCPL's convention and says so:
  * Marin ``model size`` = (n_params_nonembed + 512 * d_model) / 1e6   (NCPL's count; exact on all public runs)
  * Marin ``data size``  = batch_tokens * nominal_steps / 1e9, nominal_steps = round(total_steps / 128) * 128
    (NCPL uses the sweep's nominal token budget, a few steps off our measured total_steps)
  * StepLaw ``model size`` = n_layers * (4 d^2 + 3 d d_ff) / 1e6   (gated FFN count; our config says gelu)
  * StepLaw ``data size`` = NCPL's StepLaw token count, which is 2x our legacy tokens_total (seq_len 2048 vs our
    1024); for legacy v0 StepLaw configs we reproduce it as round(2 * tokens_total / 1e9, 1); fleet runs (any other
    dataset or seq_len) use tokens_total / 1e9.
  * the NCPL source is taken from the request's family when given (``family_from_request``), else guessed from
    the config; schedules NCPL never saw (anything but cosine/linear on Marin, cosine on StepLaw) -> None (n/a).
  * StepLaw ``model size`` keeps NCPL's gated-FFN count for every StepLaw-shaped model (that is the number NCPL
    learned for those shapes), even when a fleet run uses a 2-matrix GELU FFN.
"""

from __future__ import annotations

import math
from typing import Optional

MARIN_OPT_KEYS = {
    # optimizer -> keys after 'batch size' (in NCPL's order)
    "scion": ["beta1", "max_grad_norm", "min_lr_ratio", "min_lr"],
    "kron": ["beta1", "max_grad_norm", "min_lr_ratio", "min_lr", "preconditioner_lr"],
    "lion": ["beta1", "beta2", "max_grad_norm", "min_lr_ratio", "min_lr"],
    "muon": ["beta1", "beta2", "epsilon", "max_grad_norm", "min_lr_ratio", "min_lr", "adam_lr"],
    "soap": ["beta1", "beta2", "epsilon", "max_grad_norm", "min_lr_ratio", "min_lr", "block_size"],
}
DEFAULT_OPT_KEYS = ["beta1", "beta2", "epsilon", "max_grad_norm", "min_lr_ratio", "min_lr"]


SEEN_SCHEDULES = {"marin": {"cosine", "linear"}, "steplaw": {"cosine"}}  # all NCPL ever saw


def family_from_request(family: Optional[str]) -> Optional[str]:
    """Map a LossCast family name (request["family"]) to NCPL's source, e.g. A-MARIN -> marin, gpu-steplaw -> steplaw."""
    f = (family or "").lower()
    if "marin" in f:
        return "marin"
    if "steplaw" in f:
        return "steplaw"
    return None


def family_of(cfg: dict) -> Optional[str]:
    d = cfg.get("data", {})
    if d.get("eval_dataset") == "c4_en":
        return "marin"
    if d.get("dataset") == "openwebtext" or (d.get("tokenizer") == "gpt2" and d.get("eval_dataset") == "train"):
        return "steplaw"
    return None


def _num(x):
    """NCPL stores integral values as ints (affects text-emitted fields such as epsilon)."""
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def to_ncpl(cfg: dict, family: Optional[str] = None) -> Optional[tuple[dict, int]]:
    """Return (conf, max_step) or None if NCPL cannot express this config."""
    fam = family or family_of(cfg)
    if fam not in ("marin", "steplaw"):
        return None
    if cfg["schedule"]["lr_schedule"] not in SEEN_SCHEDULES[fam]:
        return None  # e.g. WSD: NCPL's input has no field for the cooldown; reported as n/a, never imputed
    m, o, d, s = cfg["model"], cfg["optimizer"], cfg["data"], cfg["schedule"]
    total = int(s["total_steps"])
    seq = int(d["seq_len"])
    bsz = int(round(d["batch_tokens"] / seq))
    lr = float(o["lr"])
    flr = float(s.get("final_lr_ratio") or 0.0)
    if fam == "marin":
        nominal = int(round(total / 128)) * 128
        data_size = d["batch_tokens"] * nominal / 1e9
        nonemb = cfg.get("n_params_nonembed")
        if nonemb is None:
            return None
        model_size = (nonemb + 512 * m["d_model"]) / 1e6
        hidden = m["d_model"]
    else:
        legacy = d.get("dataset") == "openwebtext" and int(d.get("seq_len", 0)) == 1024
        # legacy v0 StepLaw configs record seq_len 1024 and half the tokens NCPL uses (NCPL: seq 2048); fleet runs
        # record their true token count
        data_size = round(2 * d["tokens_total"] / 1e9, 1) if legacy else d["tokens_total"] / 1e9
        L, dm, ff = m["n_layers"], m["d_model"], m.get("d_ff") or 4 * m["d_model"]
        model_size = L * (4 * dm * dm + 3 * dm * ff) / 1e6
        hidden = ff
    conf: dict = {"source": fam, "data size": data_size, "model size": model_size, "num layers": m["n_layers"],
                  "num heads": m["n_heads"], "hidden dim": hidden}
    conf["optimizer"] = o["name"]
    conf["learning rate"] = lr
    conf["lr schedule"] = s["lr_schedule"]
    conf["warmup"] = _num(s.get("warmup_steps") or 0)
    conf["weight decay"] = _num(o.get("weight_decay") or 0)
    conf["batch size"] = bsz
    keys = MARIN_OPT_KEYS.get(o["name"], DEFAULT_OPT_KEYS) if fam == "marin" else DEFAULT_OPT_KEYS
    for k in keys:
        if k == "beta1":
            conf[k] = o.get("beta1")
        elif k == "beta2":
            conf[k] = o.get("beta2")
        elif k == "epsilon":
            eps = o.get("eps")
            conf[k] = int(round(-math.log10(eps))) if eps else None
        elif k == "max_grad_norm":
            g = o.get("grad_clip")
            conf[k] = _num(g) if fam == "marin" else (float(g) if g is not None else 0.0)
        elif k == "min_lr_ratio":
            conf[k] = _num(flr) if fam == "marin" else flr
        elif k == "min_lr":
            conf[k] = flr * lr if fam == "steplaw" else float(flr * lr)
        else:  # optimizer-specific extras live at the top level of our optimizer dict (or in 'extra')
            v = o.get(k, (o.get("extra") or {}).get(k))
            conf[k] = _num(v) if v is not None else None
    if any(v is None for v in conf.values()):
        missing = [k for k, v in conf.items() if v is None]
        raise ValueError(f"cannot fill NCPL fields {missing}")
    return conf, total
