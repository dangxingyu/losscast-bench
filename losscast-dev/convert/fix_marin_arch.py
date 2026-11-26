#!/usr/bin/env python3
"""Fix the model and tokenizer fields of the NCPL-derived Marin runs (v1 data fix, 2026-11-26).

Established from logged numbers (W&B parameter_count and total_tokens of Marin sweep runs, NCPL "model size"):
  - tokenizer: Llama-3 (meta-llama/Meta-Llama-3.1-8B), vocab 128,256; the v0 configs said GPT-NeoX / 32,000.
    130M check: W&B parameter_count 265,585,152 = 134,251,008 non-embedding + 2 x 128,256 x 512.
  - untied input/output embeddings (the count needs 2 x V x d).
  - FFN width 4d (2048/3072/4096/6144 for d = 512/768/1024/1536); v0 had 8/3 d. NCPL "model size"
    (134.51 / 302.43 / 537.46 / 1208.85 M) matches 32 x (4d^2 + 3 d 4d) for all four sizes.
  - head_dim 64, n_kv_heads = n_heads, 32 layers (unchanged).
`n_params` keeps its nominal value (130M/300M/520M/1.2B, used by the 430M split rule); `n_params_nonembed` and
`n_params_total` are added. The data-mix label ("dolma") is left as is until the reproduction run confirms the
DCLM mix. Idempotent.

    python losscast-dev/convert/fix_marin_arch.py [--dry-run]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOCAB = 128256
TOKENIZER = "meta-llama/Meta-Llama-3.1-8B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n_changed = 0
    for split in ("train", "val"):
        d = os.path.join(ROOT, "data", split)
        for rid in sorted(os.listdir(d)):
            if not rid.startswith("ncpl_marin"):
                continue
            p = os.path.join(d, rid, "config.json")
            cfg = json.load(open(p))
            before = json.dumps(cfg, sort_keys=True)
            m = cfg["model"]
            dm, L = m["d_model"], m["n_layers"]
            m["vocab_size"] = VOCAB
            m["d_ff"] = 4 * dm
            m["head_dim"] = 64
            m["n_kv_heads"] = m["n_heads"]
            m["tied_embeddings"] = False
            cfg["data"]["tokenizer"] = TOKENIZER
            nonembed = L * (4 * dm * dm + 3 * dm * 4 * dm + 2 * dm) + dm
            cfg["n_params_nonembed"] = nonembed
            cfg["n_params_total"] = nonembed + 2 * VOCAB * dm
            if json.dumps(cfg, sort_keys=True) != before:
                n_changed += 1
                if not a.dry_run:
                    with open(p, "w") as fh:
                        json.dump(cfg, fh, indent=2)  # v0 files: indent 2, no trailing newline
    print(f"changed {n_changed} Marin configs")


if __name__ == "__main__":
    main()
