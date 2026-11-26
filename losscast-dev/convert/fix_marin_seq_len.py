#!/usr/bin/env python3
"""Fix seq_len / batch_tokens / tokens_total of the NCPL-derived Marin runs (v1 data fix, 2026-11-26).

The v0 converter (ncpl_to_bench.py) read NCPL's ``block_size`` field as the sequence length. For SOAP runs
``block_size`` is the preconditioner block size (128 / 256 / 512); for all other runs the field is absent and
the converter fell back to 2048. Marin's optimizer sweeps train with sequence length 4096: with 4096, the
recomputed ``tokens_total`` matches the token count in every run name (``-2B``, ``-10B``, ``-24B`` ... ~ 20x, 40x,
80x, 160x params) to within the rounding of the names, and the raw WandB summary of a 520m-10B run reports
524,288 tokens per step (128 x 4096).

This script rewrites, for every ``ncpl_marin_*`` run in data/train and data/val:
    seq_len      -> 4096
    batch_tokens -> batch_tokens * 4096 / old_seq_len     (batch in sequences is unchanged)
    tokens_total -> tokens_total * 4096 / old_seq_len
and for SOAP runs stores the old value as ``optimizer.block_size``. It is idempotent.

    python losscast-dev/convert/fix_marin_seq_len.py [--dry-run]
"""
import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEQ = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    changed, ratios = 0, []
    for split in ("train", "val"):
        d = os.path.join(ROOT, "data", split)
        for rid in sorted(os.listdir(d)):
            if not rid.startswith("ncpl_marin"):
                continue
            p = os.path.join(d, rid, "config.json")
            cfg = json.load(open(p))
            data = cfg["data"]
            old = data["seq_len"]
            if old == SEQ:
                continue
            f = SEQ / old
            data["seq_len"] = SEQ
            data["batch_tokens"] = int(round(data["batch_tokens"] * f))
            data["tokens_total"] = int(round(data["tokens_total"] * f))
            if cfg["optimizer"]["name"] == "soap":
                cfg["optimizer"]["block_size"] = old
            m = re.search(r"-(\d+)B-", rid)
            if m:
                ratios.append(data["tokens_total"] / (int(m.group(1)) * 1e9))
            changed += 1
            if not a.dry_run:
                with open(p, "w") as fh:
                    json.dump(cfg, fh, indent=2)  # v0 files: indent 2, no trailing newline
    ratios.sort()
    n = len(ratios)
    if not n:
        print(f"changed {changed} configs (already fixed)")
        return
    print(f"changed {changed} configs; tokens_total / name-tokens: min {ratios[0]:.2f} "
          f"median {ratios[n//2]:.2f} max {ratios[-1]:.2f} (n={n})")


if __name__ == "__main__":
    main()
