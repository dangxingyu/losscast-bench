#!/usr/bin/env python3
"""Pack the repo's public train/val runs into engine/data/lcdata.tar.gz.part* (<= 4 MB each) for the pod.

    python engine/pack_data.py --repo <path to this repository>

Writes runs.jsonl (one record per run: run_id, split, family, dev flag, config, losses, code hashes, NCPL conf)
and code.jsonl (deduplicated model.py / optimizer.py texts by sha1). Only config.json, losses.json, model.py and
optimizer.py are read (never train.log, which holds the curve). The internal dev split (train only, used for all
model selection) is fixed here:
  ncpl_marin n_params >= 250M | ncpl_steplaw n_params >= 350M | nanochat n_layers >= 12 (as scripts/retrain_baselines.py)
  A-MARIN-NCC(S) n_params >= 220M | gpu-sobol n_params >= 70M | gpu-steplaw n_params >= 190M (largest public sizes)
  other lcv1 families: 25% of config_ids by hash. All seeds of a config_id fall on the same side.
"""
import argparse, hashlib, io, json, os, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lcb.ncpl_convert import to_ncpl

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
a = ap.parse_args()


def family_of(rid, cfg):
    for p in ("ncpl_marin", "ncpl_steplaw", "nanochat"):
        if rid.startswith(p):
            return p
    return cfg.get("family") or rid.split("_")[0]


def is_dev(fam, cfg):
    n = cfg.get("n_params") or 0
    if fam == "ncpl_marin": return n >= 250e6
    if fam == "ncpl_steplaw": return n >= 350e6
    if fam == "nanochat": return cfg["model"]["n_layers"] >= 12
    if fam in ("A-MARIN-NCC", "A-MARIN-NCCS"): return n >= 220e6
    if fam == "gpu-sobol": return n >= 70e6
    if fam == "gpu-steplaw": return n >= 190e6
    key = cfg.get("config_id") or cfg["run_id"]
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 4 == 0


runs, code = [], {}
for split in ("train", "val"):
    base = Path(a.repo) / "data" / split
    for d in sorted(base.iterdir()):
        if not (d / "config.json").exists() or not (d / "losses.json").exists():
            continue
        cfg = json.load(open(d / "config.json"))
        losses = json.load(open(d / "losses.json"))
        fam = family_of(d.name, cfg)
        files = {}
        for fn in ("model.py", "optimizer.py"):
            if (d / fn).exists():
                t = (d / fn).read_text()
                h = hashlib.sha1(t.encode()).hexdigest()[:16]
                code[h] = t
                files[fn] = h
        ncpl = None
        if fam in ("ncpl_marin", "ncpl_steplaw"):
            try:
                r = to_ncpl(cfg, fam.split("_")[1])
                ncpl = {"conf": r[0], "max_step": r[1]} if r else None
            except ValueError:
                ncpl = None
        runs.append({"run_id": d.name, "split": split, "family": fam,
                     "dev": bool(split == "train" and is_dev(fam, cfg)),
                     "config": cfg, "losses": losses, "files": files, "ncpl": ncpl})

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for name, lines in (("runs.jsonl", runs), ("code.jsonl", [{"h": h, "text": t} for h, t in code.items()])):
        b = "".join(json.dumps(x) + "\n" for x in lines).encode()
        ti = tarfile.TarInfo(name); ti.size = len(b); ti.mtime = 0
        tf.addfile(ti, io.BytesIO(b))
blob = buf.getvalue()
os.makedirs(a.out, exist_ok=True)
for p in Path(a.out).glob("lcdata.tar.gz.part*"):
    p.unlink()
CH = 4 * 1024 * 1024
for i in range(0, len(blob), CH):
    open(Path(a.out) / f"lcdata.tar.gz.part{i // CH:02d}", "wb").write(blob[i:i + CH])
from collections import Counter
c = Counter((r["split"], r["family"], r["dev"]) for r in runs)
for k in sorted(c): print(k, c[k])
print(f"{len(runs)} runs, {len(code)} code files, {len(blob)/1e6:.1f} MB")
