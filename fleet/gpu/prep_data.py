"""Build the fixed token pools for the GPU fleet (idempotent).

Tokenizer: EleutherAI/gpt-neox-20b (vocab 50277 -> model vocab padded to 50304); EOS (id 0)
appended after every document.
  /root/cache/tok/dclm_train.u16    training stream: DCLM-baseline-1.0 parquet shards from
                                    global-shard_01_of_10 (files in sorted order) until --train_tokens
  /root/cache/tok/dclm_heldout.u16  held-out DCLM: first --eval_tokens tokens of the first file
                                    of global-shard_10_of_10 (never used for training)
  /root/cache/tok/c4en_val.u16      C4-en validation (allenai/c4 en/c4-validation.00000-of-00008),
                                    first --eval_tokens tokens, documents in file order
A manifest (file list, token counts, sha256 of the eval arrays) is written next to them.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

OUT = "/root/cache/tok"
DCLM = "mlfoundations/dclm-baseline-1.0-parquet"
_tok = None


def _init():
    global _tok
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    _tok = Tokenizer.from_file(hf_hub_download("EleutherAI/gpt-neox-20b", "tokenizer.json"))


def _encode(texts):
    enc = _tok.encode_batch(texts, add_special_tokens=False)
    out = []
    for e in enc:
        out.extend(e.ids)
        out.append(0)
    return np.asarray(out, dtype=np.uint16)


def encode_docs(pool, docs, chunk=256):
    batches = [docs[i:i + chunk] for i in range(0, len(docs), chunk)]
    return np.concatenate(pool.map(_encode, batches)) if batches else np.zeros(0, np.uint16)


def dclm_files(api, prefix):
    fs = [f for f in api.list_repo_files(DCLM, repo_type="dataset") if f.endswith(".parquet") and prefix in f]
    return sorted(fs)


def read_parquet_texts(path):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def write(path, arr):
    tmp = path + ".tmp"
    arr.tofile(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_tokens", type=float, default=3e9)
    ap.add_argument("--eval_tokens", type=int, default=2 ** 22)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(OUT, "manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    pool = Pool(a.workers, initializer=_init)

    # --- eval sets ---------------------------------------------------------------
    p = os.path.join(OUT, "c4en_val.u16")
    if not os.path.exists(p):
        f = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
        docs = [json.loads(l)["text"] for l in gzip.open(f, "rt")]
        arr = encode_docs(pool, docs[:20000])[: a.eval_tokens]
        assert len(arr) == a.eval_tokens
        write(p, arr)
        man["c4en_val"] = dict(source="allenai/c4 en/c4-validation.00000-of-00008.json.gz (first docs)",
                               tokens=len(arr), sha256=hashlib.sha256(arr.tobytes()).hexdigest())
        print("c4en_val", len(arr), flush=True)
    p = os.path.join(OUT, "dclm_heldout.u16")
    if not os.path.exists(p):
        f0 = dclm_files(api, "global-shard_10_of_10")[0]
        docs = read_parquet_texts(hf_hub_download(DCLM, f0, repo_type="dataset"))
        arr = encode_docs(pool, docs[:30000])[: a.eval_tokens]
        assert len(arr) == a.eval_tokens
        write(p, arr)
        man["dclm_heldout"] = dict(source=f"{DCLM} {f0} (first docs)", tokens=len(arr),
                                   sha256=hashlib.sha256(arr.tobytes()).hexdigest())
        print("dclm_heldout", len(arr), flush=True)
    json.dump(man, open(man_path, "w"), indent=1)

    # --- training stream (appendable) --------------------------------------------
    p = os.path.join(OUT, "dclm_train.u16")
    done = man.get("dclm_train", {}).get("files", [])
    ntok = os.path.getsize(p) // 2 if os.path.exists(p) else 0
    if ntok != man.get("dclm_train", {}).get("tokens", 0):  # partial append -> truncate to manifest
        ntok = man.get("dclm_train", {}).get("tokens", 0)
        with open(p, "r+b" if os.path.exists(p) else "wb") as fh:
            fh.truncate(ntok * 2)
    files = dclm_files(api, "global-shard_01_of_10")
    for f in files:
        if ntok >= a.train_tokens:
            break
        if f in done:
            continue
        local = hf_hub_download(DCLM, f, repo_type="dataset")
        arr = encode_docs(pool, read_parquet_texts(local))
        with open(p, "ab") as fh:
            arr.tofile(fh)
        os.remove(os.path.realpath(local))
        ntok += len(arr)
        done.append(f)
        man["dclm_train"] = dict(source=DCLM, files=done, tokens=ntok)
        json.dump(man, open(man_path, "w"), indent=1)
        print(f"train +{len(arr)/1e6:.1f}M -> {ntok/1e9:.3f}B", flush=True)
    print("done", json.dumps({k: (v if k != "dclm_train" else {"tokens": v["tokens"], "files": len(v["files"])}) for k, v in man.items()}))


if __name__ == "__main__":
    main()
