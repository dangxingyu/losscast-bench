"""Copy the LossCast data subset (and the Paloma eval caches it uses) from the source bucket to other regional buckets.

    python -m losscast_tpu.copy_subset SRC_BUCKET PREFIX DEST_BUCKET [DEST_BUCKET ...]

Server-side GCS object copies (gcsfs rewrite) of every object under SRC_BUCKET/PREFIX, plus the three Paloma caches
(tokenized/paloma/{c4_en,dolma-v1_5,wikitext_103}-*) from SRC_BUCKET/tokenized/paloma into DEST/PREFIX/tokenized/paloma.
Skips objects that already exist with the same size. Prints LOSSCAST_COPY {json} per destination.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import gcsfs

PALOMA = ["c4_en-cf1f79", "dolma-v1_5-d3bed7", "wikitext_103-1f5636"]


def main():
    src, prefix, dests = sys.argv[1].removeprefix("gs://"), sys.argv[2].strip("/"), [d.removeprefix("gs://") for d in sys.argv[3:]]
    fs = gcsfs.GCSFileSystem()
    pairs = []
    for f, info in fs.find(f"{src}/{prefix}", detail=True).items():
        pairs.append((f, f[len(src) + 1:], info["size"]))
    for p in PALOMA:
        for f, info in fs.find(f"{src}/tokenized/paloma/{p}", detail=True).items():
            pairs.append((f, f"{prefix}/" + f[len(src) + 1:], info["size"]))
    total = sum(p[2] for p in pairs)
    print(f"{len(pairs)} objects, {total / 1e9:.1f} GB", flush=True)
    for d in dests:
        t0 = time.time()
        if d == src:
            todo = [(f, rel, sz) for f, rel, sz in pairs if not rel.startswith(prefix + "/tokenized/paloma/") or True]
            todo = [x for x in todo if x[1].startswith(prefix + "/tokenized/paloma/")]
        else:
            todo = pairs
        try:
            have = {k[len(d) + 1:]: v["size"] for k, v in fs.find(f"{d}/{prefix}", detail=True).items()}
        except Exception:
            have = {}
        todo = [x for x in todo if have.get(x[1]) != x[2]]

        def cp(x):
            f, rel, sz = x
            for attempt in range(5):
                try:
                    fs.copy(f, f"{d}/{rel}")
                    return sz
                except Exception as e:
                    print(f"retry {rel}: {e!r}"[:200], flush=True)
                    time.sleep(5 * (attempt + 1))
            raise RuntimeError(f"copy failed {rel}")

        done = 0
        with ThreadPoolExecutor(32) as ex:
            for i, sz in enumerate(ex.map(cp, todo)):
                done += sz
                if i % 200 == 0:
                    print(f"{d}: {i}/{len(todo)} {done / 1e9:.1f} GB t={time.time() - t0:.0f}s", flush=True)
        print("LOSSCAST_COPY " + json.dumps({"dest": d.split("-", 1)[-1], "objects": len(todo), "GB": round(done / 1e9, 2),
                                             "seconds": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
