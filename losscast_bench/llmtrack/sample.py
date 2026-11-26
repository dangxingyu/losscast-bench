"""Deterministic stratified sample of val runs for the LLM-track pilot.

Strata: source x model size x token-budget bucket. Quotas per source are fixed
(marin 8, steplaw 7, nanochat 5 = 20); within a source we round-robin over
strata (sorted) and draw runs with a seeded RNG, so every size and budget
regime present in val is covered before any stratum gets a second run.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

QUOTA = {"marin": 8, "steplaw": 7, "nanochat": 5}


def source_of(run_id: str) -> str:
    if run_id.startswith("ncpl_marin"):
        return "marin"
    if run_id.startswith("ncpl_steplaw"):
        return "steplaw"
    if run_id.startswith("nanochat"):
        return "nanochat"
    return "other"


def stratum(cfg: dict) -> tuple:
    m = cfg["model"]
    tok = cfg["data"]["tokens_total"]
    return (m["n_layers"], m["d_model"], round(math.log2(max(tok, 1))))


def sample(data_dir: Path, split: str = "val", seed: int = 0, quota=QUOTA) -> list[str]:
    rng = random.Random(seed)
    by_src: dict[str, dict[tuple, list[str]]] = {}
    for d in sorted((data_dir / split).iterdir()):
        if not (d / "config.json").exists() or not (d / "losses.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        by_src.setdefault(source_of(d.name), {}).setdefault(stratum(cfg), []).append(d.name)
    picked = []
    for src, n in quota.items():
        strata = by_src.get(src, {})
        keys = sorted(strata)
        rng.shuffle(keys)
        pools = {k: sorted(strata[k]) for k in keys}
        for k in keys:
            rng.shuffle(pools[k])
        out = []
        while len(out) < n and any(pools.values()):
            for k in keys:
                if pools[k] and len(out) < n:
                    out.append(pools[k].pop())
        picked += out
    return picked


def make_batches(ids: list[str], k: int = 10, seed: int = 0) -> list[list[str]]:
    """Fixed partition into batches of k: deal each source round-robin across batches, then shuffle
    the order inside each batch (so request ids carry no source order)."""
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


RULE = ("Stratified sample of the public val split, seed 0: quotas marin 8, steplaw 7, nanochat 5; within a "
        "source, strata = (n_layers, d_model, round(log2 tokens_total)) visited round-robin in a seeded random "
        "order, one seeded random run per stratum per pass. Batches: each source dealt round-robin into 2 "
        "batches of K=10, order shuffled inside a batch (seed 1). Fixed before any prediction was made.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "data"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    ids = sample(Path(a.data_dir), a.split, a.seed)
    s = json.dumps({"split": a.split, "seed": a.seed, "quota": QUOTA, "rule": RULE, "run_ids": ids,
                    "batches": make_batches(ids, 10, a.seed)}, indent=2)
    if a.output:
        Path(a.output).write_text(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
