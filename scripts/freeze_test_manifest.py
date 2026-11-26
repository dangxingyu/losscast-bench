#!/usr/bin/env python3
"""Freeze the hidden test set (EVAL_SPEC 2.4). Private machine only; output never leaves private/.

    python scripts/freeze_test_manifest.py --roots $LOSSCAST_PRIVATE_DIR/gpudata/runs \
        $LOSSCAST_PRIVATE_DIR/tpudata/runs --out $LOSSCAST_PRIVATE_DIR/test_v1/v1.0 --version v1.0
Then: python scripts/score_v1.py -p preds.json --manifest $LOSSCAST_PRIVATE_DIR/test_v1/v1.0/manifest.json
Prints only counts (safe to paste into a status file).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from losscast_bench.evaluation.fleet import freeze_manifest  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--roots", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--version", required=True)
ap.add_argument("--n-seeds", type=int, default=2)
a = ap.parse_args()
commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent.parent), "rev-parse", "HEAD"],
                        capture_output=True, text=True).stdout.strip()
rep = freeze_manifest([Path(r) for r in a.roots], Path(a.out), a.version, n_seeds=a.n_seeds, scorer_commit=commit)
print(json.dumps(rep["summary"], indent=1))
print("dropped reasons:", sorted({d["reason"] for d in rep["dropped"]}))
