#!/usr/bin/env python3
"""Move outcome fields out of nanochat config.json (v1 data fix, 2026-11-26).

The 810 nanochat configs carried the run's final validation bits-per-byte as a top-level ``extra.val_bpb``.
That is an outcome of the run, not part of the recipe: a predictor that reads config.json would see the answer.
This script moves the top-level ``extra`` block to ``outcomes.json`` in the same run directory. Idempotent.

    python losscast-dev/convert/fix_nanochat_outcomes.py [--dry-run]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n = 0
    for split in ("train", "val"):
        d = os.path.join(ROOT, "data", split)
        for rid in sorted(os.listdir(d)):
            p = os.path.join(d, rid, "config.json")
            if not os.path.exists(p):
                continue
            cfg = json.load(open(p))
            if "extra" not in cfg:
                continue
            extra = cfg.pop("extra")
            n += 1
            if not a.dry_run:
                with open(os.path.join(d, rid, "outcomes.json"), "w") as fh:
                    json.dump(extra, fh, indent=2)
                with open(p, "w") as fh:
                    json.dump(cfg, fh, indent=2)
    print(f"moved outcome fields out of {n} configs")


if __name__ == "__main__":
    main()
