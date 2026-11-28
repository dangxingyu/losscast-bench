"""Durable state of the GPU fleet in the object store: checkpoints of unfinished runs, finished bundles, run leases,
token pools. Runs under the pod's tools Python (boto3; credentials and endpoint come from the pod's environment).

Store root: $LC_STORE (bucket/prefix, given by the dispatcher). Layout, SPLIT = public | private:
  ROOT/SPLIT/gpu-ckpt/RID/HW-CODE.json   pointer {"key", "size", "sha256", "mtime", "pod", "resume_log"}
  ROOT/SPLIT/gpu-ckpt/RID/HW-CODE.<n>.pt the checkpoint it points to (versioned; older versions are deleted after)
  ROOT/SPLIT/gpu-lease/RID.json          {"owner", "t"}: refreshed while a run is live
  ROOT/SPLIT/gpu-done/RID.json.gz        bundle of a finished run (returned again if a block's output was lost)
  ROOT/public/gpu-pool/v1/...            token pools (chunks with sha256; MANIFEST.json last)
HW = GPU name class, CODE = sha of train/model/optimizer of the code dir: a checkpoint is resumed only by the same code on the same kind
of card.

  python store_sync.py pool-get | pool-put      exit 0 = done, 3 = not in the store
  python store_sync.py claim RID SPLIT OWNER CODE HW   prints JSON {"action": start|done|busy, "resumed_from": pod}
  python store_sync.py watch JOBS.json          upload loop of one block (see run_queue.py); ends on JOBS.json.stop
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("LC_STORE", "").rstrip("/")
BUCKET, _, PREFIX = ROOT.split("//")[-1].partition("/")  # a URL scheme in front is accepted
CK = "/root/ckpt"
TOK = "/root/cache/tok"
LEASE_S = 480
CHUNK = 256 << 20


def s3():
    import boto3
    from botocore.config import Config
    return boto3.client("s3", config=Config(
        s3={"addressing_style": "virtual"}, connect_timeout=20, read_timeout=120, max_pool_connections=64,
        retries={"max_attempts": 4, "mode": "standard"},
        request_checksum_calculation="when_required", response_checksum_validation="when_required"))


def k(*parts):
    return "/".join([PREFIX, *parts])


def get_json(c, key):
    try:
        return json.loads(c.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception as e:
        if (getattr(e, "response", None) or {}).get("Error", {}).get("Code") in ("NoSuchKey", "404"):
            return None
        raise


def put_json(c, key, obj):
    c.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(obj).encode())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


def transfer():
    from boto3.s3.transfer import TransferConfig
    return TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)


def upload(c, path, key):
    c.upload_file(path, BUCKET, key, Config=transfer())
    n = c.head_object(Bucket=BUCKET, Key=key)["ContentLength"]
    if n != os.path.getsize(path):
        raise RuntimeError(f"size mismatch after upload {key}")


# ---------------------------------------------------------------- token pools
def pool_prefix():
    return k("public", "gpu-pool", "v1")


def pool_get():
    c = s3()
    man = get_json(c, pool_prefix() + "/MANIFEST.json")
    if man is None:
        return 3
    os.makedirs(TOK, exist_ok=True)
    t0 = time.time()
    n_bytes = 0

    def one(f, ch):
        data = c.get_object(Bucket=BUCKET, Key=f"{pool_prefix()}/{ch['name']}")["Body"].read()
        assert hashlib.sha256(data).hexdigest() == ch["sha256"], ch["name"]
        with open(os.path.join(TOK, f["name"] + ".dl"), "r+b") as fh:
            fh.seek(ch["offset"])
            fh.write(data)
        return len(data)

    for f in man["files"]:
        with open(os.path.join(TOK, f["name"] + ".dl"), "wb") as fh:
            fh.truncate(f["size"])
    with ThreadPoolExecutor(12) as ex:
        futs = [ex.submit(one, f, ch) for f in man["files"] for ch in f["chunks"]]
        n_bytes = sum(x.result() for x in futs)
    for f in man["files"]:
        os.replace(os.path.join(TOK, f["name"] + ".dl"), os.path.join(TOK, f["name"]))
    for n, obj in (("manifest_pool.json", man["manifest_pool"]), ("manifest.json", man["manifest"])):
        json.dump(obj, open(os.path.join(TOK, n + ".tmp"), "w"), indent=1)
        os.replace(os.path.join(TOK, n + ".tmp"), os.path.join(TOK, n))
    print(f"pool-get {n_bytes/1e9:.1f} GB in {time.time()-t0:.0f} s", flush=True)
    return 0


def pool_put():
    c = s3()
    if get_json(c, pool_prefix() + "/MANIFEST.json") is not None:
        return 0
    mp = json.load(open(os.path.join(TOK, "manifest_pool.json")))
    mf = json.load(open(os.path.join(TOK, "manifest.json")))
    if not mp.get("complete") or mf.get("dclm_train", {}).get("tokens") != 3092846008:
        return 3
    files = []
    jobs = []
    for name, size in (("dclm_train.u16", mp["tokens"] * 2), ("dclm_heldout.u16", None), ("c4en_val.u16", None)):
        p = os.path.join(TOK, name)
        size = size or os.path.getsize(p)
        f = {"name": name, "size": size, "chunks": []}
        files.append(f)
        for i, off in enumerate(range(0, size, CHUNK)):
            ch = {"name": f"{name}.{i:04d}", "offset": off, "size": min(CHUNK, size - off)}
            f["chunks"].append(ch)
            jobs.append((p, ch))

    def one(p, ch):
        with open(p, "rb") as fh:
            fh.seek(ch["offset"])
            d = fh.read(ch["size"])
        ch["sha256"] = hashlib.sha256(d).hexdigest()
        c.put_object(Bucket=BUCKET, Key=f"{pool_prefix()}/{ch['name']}", Body=d)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda a: one(*a), jobs))
    put_json(c, pool_prefix() + "/MANIFEST.json", {"files": files, "manifest_pool": mp, "manifest": mf,
                                                     "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print("pool-put done", flush=True)
    return 0


# ---------------------------------------------------------------- claims
def ck_base(split, rid):
    return k(split, "gpu-ckpt", rid)


def claim(rid, split, owner, code, hw):
    """Decide what to do with a run before starting it: 'done' (bundle fetched), 'busy' (another block has it) or 'start'
    (with the checkpoint of the store, if any, put under /root/ckpt)."""
    c = s3()
    try:
        raw = c.get_object(Bucket=BUCKET, Key=k(split, "gpu-done", rid + ".json.gz"))["Body"].read()
        os.makedirs("/root/done_bundles", exist_ok=True)
        open(f"/root/done_bundles/{rid}.json.gz", "wb").write(raw)
        return {"action": "done"}
    except Exception as e:
        if (getattr(e, "response", None) or {}).get("Error", {}).get("Code") not in ("NoSuchKey", "404"):
            raise
    le = get_json(c, k(split, "gpu-lease", rid + ".json"))
    if le and le["owner"] != owner and time.time() - le["t"] < LEASE_S:
        return {"action": "busy", "owner": le["owner"]}
    put_json(c, k(split, "gpu-lease", rid + ".json"), {"owner": owner, "t": time.time()})
    out = {"action": "start"}
    local = os.path.join(CK, rid + ".pt")
    ptr = get_json(c, f"{ck_base(split, rid)}/{hw}-{code}.json")
    if ptr and not (os.path.exists(local) and os.path.getmtime(local) >= ptr["mtime"]):
        os.makedirs(CK, exist_ok=True)
        c.download_file(BUCKET, ptr["key"], local + ".dl", Config=transfer())
        if os.path.getsize(local + ".dl") != ptr["size"] or sha_file(local + ".dl") != ptr["sha256"]:
            os.remove(local + ".dl")
            return dict(out, note="checkpoint failed its checksum; starting from zero")
        os.utime(local + ".dl", (ptr["mtime"], ptr["mtime"]))
        os.replace(local + ".dl", local)
        out["resumed_from"] = ptr.get("pod")
        out["resume_log"] = ptr.get("resume_log", []) + [{"from": ptr.get("pod"), "t": round(time.time())}]
    return out


# ---------------------------------------------------------------- upload loop of one block
def watch(path):
    """JOBS.json = {"owner": ..., "runs": {rid: {"split", "code", "hw", "state": running|done|...,"resume_log"}}}; rewritten by
    run_queue as runs start and end. JOBS.json.stop: one last pass, then exit."""
    c = s3()
    sent, last_lease, cleaned = {}, 0.0, set()
    pod = os.environ.get("MK_RUN", "?")
    while True:
        stop = os.path.exists(path + ".stop")
        try:
            J = json.load(open(path))
        except (OSError, ValueError):
            J = {"owner": "?", "runs": {}}
        if time.time() - last_lease > 60:
            last_lease = time.time()
            for rid, r in J["runs"].items():
                if r["state"] == "running":
                    try:
                        put_json(c, k(r["split"], "gpu-lease", rid + ".json"), {"owner": J["owner"], "t": time.time()})
                    except Exception as e:
                        print("lease", rid, type(e).__name__, str(e)[:160], flush=True)
        for rid, r in J["runs"].items():
            p = os.path.join(CK, rid + ".pt")
            try:
                mt = os.path.getmtime(p)
            except OSError:
                mt = None
            if r["state"] == "done" and rid not in cleaned:
                try:
                    b = f"/root/done_bundles/{rid}.json.gz"
                    if os.path.exists(b):
                        c.upload_file(b, BUCKET, k(r["split"], "gpu-done", rid + ".json.gz"))
                    for o in c.list_objects_v2(Bucket=BUCKET, Prefix=ck_base(r["split"], rid) + "/").get("Contents", []):
                        c.delete_object(Bucket=BUCKET, Key=o["Key"])
                    c.delete_object(Bucket=BUCKET, Key=k(r["split"], "gpu-lease", rid + ".json"))
                    cleaned.add(rid)
                except Exception as e:
                    print("done", rid, type(e).__name__, str(e)[:160], flush=True)
            elif mt and r["state"] in ("running", "checkpointed") and sent.get(rid) != mt:
                try:
                    tmp = os.path.join(CK, rid + ".snap")
                    if os.path.exists(tmp):
                        os.remove(tmp)
                    os.link(p, tmp)
                    mt = os.path.getmtime(tmp)
                    key = f"{ck_base(r['split'], rid)}/{r['hw']}-{r['code']}.{int(mt*1000)}.pt"
                    old = get_json(c, f"{ck_base(r['split'], rid)}/{r['hw']}-{r['code']}.json")
                    upload(c, tmp, key)
                    put_json(c, f"{ck_base(r['split'], rid)}/{r['hw']}-{r['code']}.json",
                             {"key": key, "size": os.path.getsize(tmp), "sha256": sha_file(tmp), "mtime": mt,
                              "pod": pod, "resume_log": r.get("resume_log", [])})
                    if old and old["key"] != key:
                        c.delete_object(Bucket=BUCKET, Key=old["key"])
                    os.remove(tmp)
                    sent[rid] = mt
                except FileNotFoundError:  # finished meanwhile
                    pass
                except Exception as e:
                    print("ckpt", rid, type(e).__name__, str(e)[:160], flush=True)
        if stop:
            return 0
        time.sleep(15)


def main():
    cmd = sys.argv[1]
    if not ROOT:
        print("LC_STORE not set")
        return 4
    if cmd == "pool-get":
        return pool_get()
    if cmd == "pool-put":
        return pool_put()
    if cmd == "claim":
        print("CLAIM " + json.dumps(claim(*sys.argv[2:7])), flush=True)
        return 0
    if cmd == "watch":
        return watch(sys.argv[2])
    return 2


if __name__ == "__main__":
    sys.exit(main())
