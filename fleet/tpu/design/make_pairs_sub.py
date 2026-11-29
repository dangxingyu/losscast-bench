"""Seed-1 partners of round-1 A-MARIN-NCCS (subset) configs that have seed 0 only, restricted to int(config_id, 16) % 4 in {1, 2}
(the rule is on the hash, not on results). No new configs. Small pools only.
    python make_pairs_sub.py SPEC_DIR STATE_JSON"""
import json
import sys
from pathlib import Path

out, state = Path(sys.argv[1]), json.load(open(sys.argv[2]))
out.mkdir(parents=True, exist_ok=True)
byc = {}
for rid, r in state.items():
    if r.get("config_id") and r.get("data_mix") == "nemotron_sub" and r.get("split") == "public" and r.get("state") == "succeeded":
        byc.setdefault(r["config_id"], []).append((rid, r["spec"]))
n = 0
for cid, rows in byc.items():
    if len(rows) != 1 or not rows[0][0].endswith("-s0") or cid.startswith("check-") or int(cid, 16) % 4 not in (1, 2) or rows[0][0][:-1] + "1" in state:
        continue
    s = json.load(open(rows[0][1]))
    for k in ("tpu", "region", "regions", "preemptible", "timeout_s", "max_retries", "pool", "est_hours", "memory", "fleet_commit"):
        s.pop(k, None)
    s["train"] = {k: v for k, v in s["train"].items() if not k.startswith("per_device")}
    s.update(run_id=rows[0][0][:-1] + "1", seed=1, pools=["v5e-4", "v5e-8", "v6e-4"])
    (out / f"{s['run_id']}.json").write_text(json.dumps(s, indent=1))
    n += 1
print(n, "pair specs")
