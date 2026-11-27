"""CPU job: print the store copies of run curves (curve.json written by lc_train's tracker) as log lines.

    python -m losscast_tpu.fetch_curves SPLIT_DIR RUN_ID [RUN_ID ...]

Looks in every bucket of $LOSSCAST_REGION_BUCKETS under $LOSSCAST_STORE_PREFIX/SPLIT_DIR/RUN_ID/curve.json and prints
LOSSCAST_CURVE {"run_id", "region", "eval": {...}} per run found (eval losses only).
"""
import json
import os
import sys

import gcsfs


def main():
    split, runs = sys.argv[1], sys.argv[2:]
    fs = gcsfs.GCSFileSystem()
    buckets = json.loads(os.environ["LOSSCAST_REGION_BUCKETS"])
    pre = os.environ["LOSSCAST_STORE_PREFIX"].strip("/")
    for rid in runs:
        for region, b in buckets.items():
            p = f"{b.removeprefix('gs://')}/{pre}/{split}/{rid}/curve.json"
            try:
                c = json.loads(fs.cat(p))
            except Exception:
                continue
            print("LOSSCAST_CURVE " + json.dumps({"run_id": rid, "region": region, "eval": c.get("eval", {})}), flush=True)


if __name__ == "__main__":
    main()
