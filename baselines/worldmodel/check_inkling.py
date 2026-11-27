#!/usr/bin/env python3
"""Rung 4 feasibility: can thinkingmachines/Inkling-2-Mini be fine-tuned cleanly here? (metadata only, no weights)"""
import json, os, sys
from huggingface_hub import HfApi, hf_hub_download
out = os.environ.get("MK_EXEC_OUT", ".")
rep = {}
api = HfApi()
for rid in ("thinkingmachines/Inkling-2-Mini", "Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-8B"):
    try:
        info = api.model_info(rid, files_metadata=True)
        files = [(s.rfilename, s.size) for s in info.siblings]
        rep[rid] = {"sha": info.sha, "n_files": len(files), "total_GB": sum((s or 0) for _, s in files) / 1e9,
                    "files": [f for f, _ in files][:60], "library": getattr(info, "library_name", None),
                    "tags": info.tags[:40]}
        try:
            cfg = json.load(open(hf_hub_download(rid, "config.json")))
            rep[rid]["config"] = {k: cfg[k] for k in list(cfg)[:60]}
        except Exception as e:
            rep[rid]["config_err"] = repr(e)
        try:
            import transformers
            from transformers import AutoConfig
            AutoConfig.from_pretrained(rid)
            rep[rid]["transformers_" + transformers.__version__] = "AutoConfig ok"
        except Exception as e:
            rep[rid]["transformers_err"] = repr(e)[:500]
    except Exception as e:
        rep[rid] = {"err": repr(e)[:500]}
json.dump(rep, open(f"{out}/inkling_check.json", "w"), indent=1)
print(json.dumps(rep, indent=1)[:6000])
