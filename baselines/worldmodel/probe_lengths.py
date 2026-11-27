#!/usr/bin/env python3
"""Prefix token lengths per family and render mode (for compute planning); prints one rendered sample per family."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer
from wm.data import load_runs, Renderer
runs, code = load_runs()
tok = AutoTokenizer.from_pretrained("/root/cache/models/Qwen3-1.7B")
out = {}
for mode, cc in (("json", 0), ("json+code", 24000)):
    R = Renderer(tok, mode=mode, code=code, code_chars=cc)
    for f in sorted({r["family"] for r in runs}):
        rs = [r for r in runs if r["family"] == f][::10]
        L = [len(R.prefix(r)[0]) for r in rs]
        out[f"{mode}/{f}"] = {"mean": float(np.mean(L)), "max": int(np.max(L)), "n_all": sum(r["family"] == f for r in runs)}
        if mode == "json":
            print("=====", f, "\n" + tok.decode(R.prefix(rs[0])[0]))
print(json.dumps(out, indent=1))
json.dump(out, open(os.environ.get("MK_EXEC_OUT", ".") + "/lengths.json", "w"), indent=1)
