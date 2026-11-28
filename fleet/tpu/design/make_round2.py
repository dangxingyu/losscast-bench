"""A-MARIN-NCC public fleet design, round 2 (2026-11-28): the same scrambled-Sobol sequence (12 dims, same scramble seed),
points 1537.. . Blocks (the point index decides; nothing else of the pipeline changes):
  full   1537-2048  original box, full mix only (v4 us-central2 pools): family A-MARIN-NCC
  large  2049-2304  non-embedding size 150M-500M (log), 1x-2x Chinchilla; hash % 2 == 0 runs on the full mix (v4), the rest on the subset (v5p / v6e-16)
  pairs  seed 1 of round-1 A-MARIN-NCC (full mix) configs that had one seed (no new configs)
Seeds: int(config_id, 16) % 2 == 0 gets seeds 0 and 1, the rest seed 0.
    python make_round2.py OUT_DIR SPEC_DIR STATE_JSON [SPEC_DIR1]
"""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_public as M
from sobol import sobol

V4 = ["c2-v4-8", "c2-v4-16", "c2-v4-32", "c2-v4p-8", "c2-v4p-16"]
V4BIG = ["c2-v4-32", "c2-v4-64"]
SUBBIG = ["v5p-16", "v5p-32", "v5p-64", "v6e-16"]
N2 = 2304
_shape = M.shape


def shape_large(us, ua):
    n = M.logu(us, 150e6, 500e6)
    r = M.logu(ua, 16, 96)
    d = int(min(1536, max(512, round((n * r / 16) ** (1 / 3) / 128) * 128)))
    L = int(min(48, max(4, round(n / (16 * d * d)))))
    if d == 768 and L == 32:
        L = 30
    return d, L


def main():
    out, specdir, state = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))
    pts = sobol(N2 + 1, len(M.DIMS), M.SCRAMBLE_SEED)[1:]
    seen = {r["config_id"] for r in state.values() if r.get("config_id")}
    configs, specs = [], []
    for i, u in list(enumerate(pts))[1536:]:
        if i >= 2048:  # large / long block
            M.shape = shape_large
            u = list(u)
            u[8] = 2 / 3 + u[8] / 3  # 1x-2x (log)
            blk = "large"
        else:
            M.shape = _shape
            blk = "full"
        c = M.build(i, u)
        if c["config_id"] in seen:
            continue
        seen.add(c["config_id"])
        h = int(c["config_id"], 16)
        c["seeds"] = [0, 1] if h % 2 == 0 else [0]
        c["block"] = blk
        c["data"] = "full" if blk == "full" or (h // 2) % 2 == 0 else "subset"
        configs.append(c)
        p = c["params"]
        for s in c["seeds"]:
            rid = f"r{i:04d}-{c['config_id'][:6]}-s{s}"
            spec = {"run_id": rid, "family": M.FAMILY, "split_dir": "public", "seed": s, "config_id": c["config_id"],
                    "model": p["model"], "optimizer": p["optimizer"], "train": {**p["train"], "train_log_every": 10, "ckpt_minutes": 15},
                    "eval_sets": M.EVAL_SETS, "data_mix": "nemotron", "est_train_flops": c["est_train_flops"], "sobol_index": i,
                    "chinchilla_mult": p["chinchilla_mult"],
                    "pools": V4 if blk == "full" else (V4BIG if c["data"] == "full" else SUBBIG)}
            specs.append(spec)
    # pairs: seed 1 for round-1 full-mix configs with seed 0 only
    pairs = 0
    byc = {}
    for rid, r in state.items():
        if r.get("config_id") and r.get("data_mix") == "nemotron" and r.get("split") == "public" and r.get("state") == "succeeded":
            byc.setdefault(r["config_id"], []).append((rid, r["spec"]))
    for cid, rows in byc.items():
        base = [x for x in rows if x[0].endswith("-s0")]
        if len(rows) > 1 or not base:
            continue
        rid, sp = base[0]
        try:
            s = json.load(open(sp))
        except OSError:
            continue
        for key in ("tpu", "region", "regions", "preemptible", "timeout_s", "max_retries", "pool", "est_hours", "memory", "fleet_commit"):
            s.pop(key, None)
        s["train"] = {k: v for k, v in s["train"].items() if not k.startswith("per_device")}
        s.update(run_id=rid[:-1] + "1", seed=1, pools=V4, data_mix="nemotron")
        specs.append(s)
        pairs += 1
    design = {"family": "A-MARIN-NCC", "round": 2, "created": "2026-11-28", "note": __doc__, "sobol": {"scramble_seed": M.SCRAMBLE_SEED, "n": N2, "dims": M.DIMS, "points": "1537-2304"},
              "box_round1": M.BOX, "box_large": {"size_nonembed": [150e6, 500e6, "log"], "chinchilla_mult": [1, 2, "log"], "d_model": [512, 1536, "multiple of 128"], "n_layers": [4, 48, "int"]},
              "configs": configs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "design_A-MARIN-NCC-fleet-round2.json").write_text(json.dumps(design, indent=1))
    specdir.mkdir(parents=True, exist_ok=True)
    for s in specs:
        (specdir / f"{s['run_id']}.json").write_text(json.dumps(s, indent=1))
    print(len(configs), "configs", len(specs), "run specs", pairs, "pair runs")


if __name__ == "__main__":
    main()
