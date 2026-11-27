"""Build a stratified token subset of one Levanter cache (CPU Iris job; runs in the cache's region).

    python -m losscast_tpu.make_subset SRC_CACHE DEST_CACHE TARGET_TOKENS [N_BLOCKS]

SRC_CACHE/DEST_CACHE are cache roots (the directory holding `train/`). The subset is N_BLOCKS contiguous runs of
whole documents whose starts are evenly spaced over the source's document index (block i starts at document
floor(i * n_rows / N_BLOCKS)), each holding TARGET_TOKENS / N_BLOCKS tokens, so it is a stratified sample over the
whole cache (the source is ordered by crawl snapshot and shard). Documents are copied unchanged. Writes
DEST_CACHE/train/{input_ids/{data,offsets}, shard_ledger.json} in Levanter's consolidated layout plus
DEST_CACHE/losscast_subset.json (provenance: source, blocks, rows, tokens). Prints LOSSCAST_SUBSET {json} at the end.
"""
import json
import sys
import time

import numpy as np
from levanter.store.jagged_array import JaggedArrayStore, PreparedBatch
from rigging.filesystem.storage_path import StoragePath


def main():
    src, dest, target = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"), int(float(sys.argv[3]))
    n_blocks = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    t0 = time.time()
    s = JaggedArrayStore.open(f"{src}/train/input_ids", mode="r", dtype=np.int32)
    n_rows = s.num_rows
    total_tokens = s.data_size
    dtype = s.data.dtype.numpy_dtype
    print(f"source rows={n_rows} tokens={total_tokens} dtype={dtype}", flush=True)
    d = JaggedArrayStore.open(f"{dest}/train/input_ids", mode="w", dtype=dtype)
    per_block = target // n_blocks
    avg_len = total_tokens / n_rows
    blocks = []
    for i in range(n_blocks):
        start = (i * n_rows) // n_blocks
        limit = ((i + 1) * n_rows) // n_blocks
        want_rows = int(per_block / avg_len * 1.5) + 16
        stop = min(limit, start + want_rows)
        # offsets[k + 1] = end of row k; start of row k = offsets[k] (k >= 1) or 0
        ends = np.asarray(s.offsets[start + 1: stop + 1].read().result(), dtype=np.int64)
        begin = 0 if start == 0 else int(s.offsets[start].read().result())
        rel = ends - begin
        k = int(np.searchsorted(rel, per_block, side="left")) + 1  # rows needed to reach per_block tokens
        k = min(k, len(rel))
        end = begin + int(rel[k - 1])
        data = np.asarray(s.data[begin:end].read().result())
        d.extend(PreparedBatch(data.astype(dtype, copy=False), rel[:k].copy(), None))
        blocks.append([start, start + k, int(end - begin)])
        if i % 16 == 0:
            print(f"block {i}/{n_blocks} rows {start}..{start + k} tokens {end - begin} "
                  f"zero_frac {float(np.mean(data == 0)):.4f} t={time.time() - t0:.0f}s", flush=True)
    rows, toks = d.num_rows, d.data_size
    led = json.loads(StoragePath(f"{src}/train/shard_ledger.json").read_text())
    led.update(total_num_rows=rows, shard_rows={"losscast_subset": rows}, is_finished=True,
               finished_shards=["losscast_subset"], field_counts={})
    led.pop("field_counts_by_shard", None)
    StoragePath(f"{dest}/train/shard_ledger.json").write_text(json.dumps(led))
    # verify: random rows read back equal the source rows
    rng = np.random.default_rng(0)
    cum = np.cumsum([0] + [b[1] - b[0] for b in blocks])
    for j in rng.integers(0, rows, 20):
        bi = int(np.searchsorted(cum, j, side="right") - 1)
        srow = blocks[bi][0] + (j - cum[bi])
        a, b = np.asarray(d[int(j)]), np.asarray(s[int(srow)])
        assert a.shape == b.shape and (a == b).all(), (j, srow)
    prov = {"source": src.split("/", 3)[-1], "n_blocks": n_blocks, "target_tokens": target, "rows": rows,
            "tokens": toks, "source_rows": n_rows, "source_tokens": total_tokens, "blocks": blocks,
            "method": "stratified contiguous document blocks, evenly spaced over the source document index",
            "seconds": round(time.time() - t0)}
    StoragePath(f"{dest}/losscast_subset.json").write_text(json.dumps(prov))
    print("LOSSCAST_SUBSET " + json.dumps({k: v for k, v in prov.items() if k != "blocks"}), flush=True)


if __name__ == "__main__":
    main()
