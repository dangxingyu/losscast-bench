#!/usr/bin/env python3
"""Reference predictions for the LLM-track pilot targets, on each target's logged step grid.

    python scripts/llmtrack_refs.py --targets pilot_targets.json -o <dir>

Writes <dir>/nearest.json (+ .neighbours.json): curve of the nearest public run in the same pool
the session saw (losscast_bench.llmtrack.nearest), and <dir>/chinchilla.json: Hoffmann et al.
coefficients (no fit) evaluated at tokens seen = step/total_steps * tokens_total, ln(vocab) at step 0.
Both are CPU-trivial (seconds).
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from losscast_bench.baselines.chinchilla import chinchilla_loss  # noqa: E402
from losscast_bench.llmtrack.nearest import predict as nearest_predict  # noqa: E402
from losscast_bench.schema import RunConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--public", default="train,val")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t = json.loads(Path(a.targets).read_text())
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    dd = Path(a.data_dir)
    preds, nb = nearest_predict(t["batches"], dd, public_splits=tuple(a.public.split(",")))
    (od / f"nearest{a.tag}.json").write_text(json.dumps({"runs": preds}) + "\n")
    (od / f"nearest{a.tag}.neighbours.json").write_text(json.dumps(nb, indent=2) + "\n")
    ch = []
    for rid in t["run_ids"]:
        c = RunConfig.from_dict(json.loads((dd / "val" / rid / "config.json").read_text()))
        steps = sorted(int(s) for s in json.loads((dd / "val" / rid / "losses.json").read_text()))
        T, D, N = c.schedule.total_steps, c.data.tokens_total, c.model.n_params_approx
        p = {str(s): (math.log(c.model.vocab_size) if s == 0 else chinchilla_loss(N, max(1.0, s / T * D)))
             for s in steps}
        ch.append({"run_id": rid, "predictions": p})
    (od / "chinchilla.json").write_text(json.dumps({"runs": ch}) + "\n")
    print(json.dumps(nb, indent=2))


if __name__ == "__main__":
    main()
