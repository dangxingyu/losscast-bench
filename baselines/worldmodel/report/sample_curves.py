#!/usr/bin/env python3
"""Sample val curves: truth vs the final model vs NCPL-intermediate (runs at the 50th/90th percentile of our error)."""
import gzip, json, sys, tarfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
pack, ours_p, ncpl_p, out = sys.argv[1:5]
tf = tarfile.open(pack)
runs = {}
for l in tf.extractfile("runs.jsonl"):
    r = json.loads(l)
    if r["split"] == "val":
        runs[r["run_id"]] = r
ld = lambda p: {x["run_id"]: {int(k): v for k, v in x["predictions"].items()} for x in json.load(gzip.open(p))["runs"]}
A, B = ld(ours_p), ld(ncpl_p)
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.2))
groups = [("ncpl_marin", lambda r: (r["config"].get("n_params") or 0) < 8e8, "Marin 520M"),
          ("ncpl_marin", lambda r: (r["config"].get("n_params") or 0) > 8e8, "Marin 1.2B"),
          ("ncpl_steplaw", lambda r: True, "StepLaw"), ("nanochat", lambda r: True, "nanochat")]
panels = []
for fam, sel, name in groups:
    rs = [r for r in runs.values() if r["family"] == fam and sel(r)]
    def err(r):
        L = {int(k): v for k, v in r["losses"].items()}; T = r["config"]["schedule"]["total_steps"]
        st = [s for s in sorted(L) if s >= 0.1 * T]
        return np.mean([abs(A[r["run_id"]][s] - L[s]) for s in st])
    rs.sort(key=err)
    for q in (0.5, 0.9):
        if len(panels) < 6 and (fam != "nanochat" or q == 0.5) and not (name == "StepLaw" and q == 0.9 and False):
            panels.append((rs[int(q * (len(rs) - 1))], f"{name}, p{int(q*100)} of our error"))
for ax, (r, title) in zip(axes.flat, panels[:6]):
    L = {int(k): v for k, v in r["losses"].items()}; T = r["config"]["schedule"]["total_steps"]
    st = [s for s in sorted(L) if s >= 0.1 * T]
    ax.plot(st, [L[s] for s in st], color="black", lw=2.0, alpha=0.35, label="truth")
    ax.plot(st, [A[r["run_id"]][s] for s in st], color="#1f77b4", lw=1.1, label="final model (ours)")
    if r["run_id"] in B:
        ax.plot(st, [B[r["run_id"]][s] for s in st], color="#888888", lw=1.0, ls="--", label="NCPL-intermediate")
    ax.set_title(title, fontsize=7, loc="left")
    ax.set_xlabel("step"); ax.set_ylabel("eval loss (nats)")
axes.flat[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(out, dpi=140)
print("ok", [p[0]["run_id"] for p in panels])
