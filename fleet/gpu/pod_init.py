"""Start of every job (idempotent, cheap to repeat after a pod replacement).

python3 pod_init.py NEED   with NEED in {legacy, pool}
  1. under a pod-wide lock (cards share /root): setup_pod.sh (venv with CUDA torch; a no-op when present);
  2. token pools: if the stage NEED is not ready, make sure exactly one prep_data.py runs on the pod (it holds
     /root/.lc_prep.lock; a killed prep is resumed by the next job) and wait until the stage is ready:
       legacy = eval sets + the 27-file first-generation pool (manifest.json)
       pool   = eval sets + the fixed 2^33-token pool (manifest_pool.json "complete")
The prep keeps running in the background of the job that started it while that job trains.
"""
import fcntl
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = "/root/cache/tok"


def ready(need):
    try:
        man = json.load(open(os.path.join(TOK, "manifest.json")))
        if "c4en_val" not in man or "dclm_heldout" not in man:
            return False
        if need == "legacy":
            return man.get("dclm_train", {}).get("tokens") == 3092846008
        return bool(json.load(open(os.path.join(TOK, "manifest_pool.json"))).get("complete"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def main():
    need = sys.argv[1] if len(sys.argv) > 1 else "pool"
    os.makedirs("/root/logs", exist_ok=True)
    with open("/root/.lc_setup.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        rc = subprocess.call(["bash", os.path.join(HERE, "setup_pod.sh")])
        if rc:
            sys.exit(rc)
    t0 = time.time()
    sync = [os.environ.get("MK_TOOLS_PY", ""), os.path.join(HERE, "store_sync.py")]
    if not ready(need) and os.environ.get("LC_STORE") and sync[0]:  # the pools are kept in the store: fetch, do not rebuild
        with open("/root/.lc_fetch.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            pf = os.open("/root/.lc_prep.lock", os.O_CREAT | os.O_WRONLY)
            try:
                fcntl.flock(pf, fcntl.LOCK_EX | fcntl.LOCK_NB)  # not while a prep_data.py is building them here
                if not ready(need):
                    rc = subprocess.call(sync + ["pool-get"])
                    print(f"pod_init: pool-get rc={rc} after {time.time() - t0:.0f} s", flush=True)
            except BlockingIOError:
                pass
            os.close(pf)
    while not ready(need):
        fd = os.open("/root/.lc_prep.lock", os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            log = open("/root/logs/prep.log", "a")
            subprocess.Popen(["/root/venv/bin/python", os.path.join(HERE, "prep_data.py")], stdout=log,
                             stderr=subprocess.STDOUT, pass_fds=(fd,), cwd=HERE)
            print("pod_init: started prep_data.py", flush=True)
        except BlockingIOError:
            pass
        os.close(fd)  # the child (if started) keeps the lock until it exits
        if time.time() - t0 > 90 * 60:
            print("pod_init: token pool not ready after 90 min", flush=True)
            sys.exit(1)
        time.sleep(20)
        if int(time.time() - t0) % 120 < 20:
            try:
                tail = [l for l in open("/root/logs/prep.log", errors="replace").read().splitlines() if l.strip()][-1:]
                print(f"pod_init: waiting {time.time() - t0:.0f} s; prep: {tail[0][:120] if tail else '-'}", flush=True)
            except FileNotFoundError:
                pass
    if os.environ.get("LC_STORE") and sync[0] and ready("pool") and ready("legacy") and not os.path.exists("/root/.lc_pool_put"):
        open("/root/.lc_pool_put", "w").close()  # keep the complete pool in the store (a no-op when it is there)
        subprocess.Popen(sync + ["pool-put"], stdout=open("/root/logs/pool_put.log", "a"), stderr=subprocess.STDOUT)
    print(f"pod_init: {need} ready after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
