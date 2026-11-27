"""Deterministic stratified sample of val runs for the LLM-track scale-up (240 targets, 24 sessions of K=10).

Strata (each source has its own quota and its own stratum key):
  marin    (quota 100): optimizer x model size (520m / 1.2b); inside a stratum, runs are drawn
                        round-robin over token-budget buckets (round(log2 tokens_total)).
  steplaw  (quota  90): model size (13x1280 / 16x2048) x lr region (<1e-3, [1e-3, 2e-3), >=2e-3)
                        x batch region (<=64k tokens, 128k-384k, >=512k).
  nanochat (quota  50): depth (d18 / d24) x run length (short ~0.1B tokens / long ~1B) x matrix lr
                        (short runs only; long runs form one stratum per depth).
Within a source, strata are visited round-robin in a seeded random order and one seeded random run is
taken per stratum per pass, so every stratum is covered before any stratum gets a second run.
Batches: every source is dealt round-robin over the 24 batches, then the order inside a batch is
shuffled (request ids carry no source order).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from .sample import source_of

QUOTA = {"marin": 100, "steplaw": 90, "nanochat": 50}
K = 10


def _size(cfg: dict) -> str:
    m = cfg["model"]
    return f"{m['n_layers']}x{m['d_model']}"


def stratum(src: str, cfg: dict) -> tuple:
    if src == "marin":
        return (cfg["optimizer"]["name"], _size(cfg))
    if src == "steplaw":
        lr, bt = cfg["optimizer"]["lr"], cfg["data"]["batch_tokens"]
        lr_r = "lr_low" if lr < 1e-3 else ("lr_mid" if lr < 2e-3 else "lr_high")
        bs_r = "bs_small" if bt <= 65536 else ("bs_mid" if bt <= 393216 else "bs_large")
        return (_size(cfg), lr_r, bs_r)
    if src == "nanochat":
        long_run = cfg["data"]["tokens_total"] > 5e8
        mlr = cfg["optimizer"].get("extra", {}).get("matrix_lr", cfg["optimizer"]["lr"])
        return (_size(cfg), "long") if long_run else (_size(cfg), "short", f"mlr{mlr:g}")
    raise ValueError(src)


def sub_bucket(src: str, cfg: dict) -> int:
    """Secondary key used to spread draws inside a stratum (Marin: token budget)."""
    return round(math.log2(max(cfg["data"]["tokens_total"], 1))) if src == "marin" else 0


def sample(data_dir: Path, split: str = "val", seed: int = 0, quota=QUOTA) -> tuple[list[str], dict]:
    rng = random.Random(seed)
    by_src: dict[str, dict[tuple, dict[int, list[str]]]] = {}
    for d in sorted((data_dir / split).iterdir()):
        if not (d / "config.json").exists() or not (d / "losses.json").exists():
            continue
        src = source_of(d.name)
        if src not in quota:
            continue
        cfg = json.loads((d / "config.json").read_text())
        by_src.setdefault(src, {}).setdefault(stratum(src, cfg), {}).setdefault(sub_bucket(src, cfg), []).append(d.name)
    picked, info = [], {}
    for src, n in quota.items():
        strata = by_src[src]
        keys = sorted(strata)
        rng.shuffle(keys)
        pools = {}
        for k in keys:
            subs = sorted(strata[k])
            rng.shuffle(subs)
            lists = {s: sorted(strata[k][s]) for s in subs}
            for s in subs:
                rng.shuffle(lists[s])
            order = []  # round-robin over sub-buckets inside the stratum
            while any(lists.values()):
                for s in subs:
                    if lists[s]:
                        order.append(lists[s].pop())
            pools[k] = order
        out, got = [], {k: 0 for k in keys}
        while len(out) < n and any(pools.values()):
            for k in keys:
                if pools[k] and len(out) < n:
                    out.append(pools[k].pop(0))
                    got[k] += 1
        picked += out
        info[src] = {"population": sum(len(v) for s in strata.values() for v in s.values()),
                     "strata": {"|".join(k): {"population": sum(len(v) for v in strata[k].values()), "sampled": got[k]}
                                for k in sorted(keys)}}
    return picked, info


def make_batches(ids: list[str], k: int = K, seed: int = 0) -> list[list[str]]:
    rng = random.Random(seed + 1)
    nb = len(ids) // k
    batches: list[list[str]] = [[] for _ in range(nb)]
    i = 0
    for src in QUOTA:
        for rid in [r for r in ids if source_of(r) == src]:
            batches[i % nb].append(rid)
            i += 1
    for b in batches:
        rng.shuffle(b)
    return batches


RULE = __doc__.split("\n", 1)[1].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    ids, info = sample(Path(a.data_dir), a.split, a.seed)
    batches = make_batches(ids, K, a.seed)
    assert sorted(sum(batches, [])) == sorted(ids) and all(len(b) == K for b in batches)
    d = {"split": a.split, "seed": a.seed, "quota": QUOTA, "k": K, "rule": RULE, "run_ids": ids,
         "batches": batches, "strata": info}
    d["sha256_run_ids"] = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()
    s = json.dumps(d, indent=2)
    if a.output:
        Path(a.output).write_text(s + "\n")
    print(json.dumps({k: (v if k != "run_ids" and k != "batches" else len(v)) for k, v in d.items() if k != "rule"},
                     indent=1)[:4000])


if __name__ == "__main__":
    main()
