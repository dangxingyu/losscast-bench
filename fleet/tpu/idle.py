"""Summarize TPU slices from a list-workers JSON dump: per scale group, slices idle vs busy."""
import json, sys, collections
w = json.load(open(sys.argv[1]))["workers"]
slices = collections.defaultdict(lambda: {"hosts": 0, "busy": set(), "group": None, "healthy": True})
for x in w:
    g = x.get("scale_group", "")
    if not g.startswith("tpu"):
        continue
    name = x["metadata"].get("tpu_name") or x["worker_id"]
    s = slices[name]; s["hosts"] += 1; s["group"] = g; s["healthy"] &= x.get("healthy", False)
    s["busy"].update(j.rsplit("/", 1)[0] for j in x.get("running_job_ids", []))
agg = collections.defaultdict(lambda: [0, 0, []])
for n, s in slices.items():
    a = agg[s["group"]]
    if s["busy"]:
        a[1] += 1; a[2].extend(sorted(s["busy"])[:1])
    else:
        a[0] += 1
for g in sorted(agg):
    idle, busy, jobs = agg[g]
    print(f"{g:45s} idle={idle:3d} busy={busy:3d}  e.g. {', '.join(j for j in jobs[:3])}")
