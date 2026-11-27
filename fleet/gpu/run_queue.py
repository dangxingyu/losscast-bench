"""Pack many runs onto one GPU: work a block of specs with K concurrent train.py processes.

Usage: python run_queue.py BLOCK.json.gz [--k 3] [--minutes 55] [--out_copy $MK_EXEC_OUT] [--done FILE]
       python run_queue.py QUEUE.jsonl [QUEUE2.jsonl ...] ...     (plain queues, as before)

BLOCK.json.gz = {"specs": [spec, ...], "est": {run_id: estimated minutes when packed K-wide}} written by the
dispatcher (fleet_dispatch.py); the specs travel inside the job command, never through the workspace.
Specs are started in order while fewer than K run; a spec is started only if its estimate fits in the time left
(x --fit), otherwise it is left for another block (status "skipped"). A run that hits the deadline is
checkpointed in /root/ckpt (status "checkpointed") and resumed by a later block on the same pod.
Families of the first generation (gpu-steplaw, B-SCHED-gpu, B-OPT-gpu) run legacy/train.py, the byte-identical
code of their recorded commit; every other family runs train.py.

Claims: /root/claims/RUN_ID (O_EXCL, expires at the block deadline) so blocks on different cards of a pod never
run the same spec. Each finished run is returned as OUT/runs/RUN_ID.json.gz ({"config", "losses", "evals",
"meta"}), a status line is appended to OUT/queue_status.jsonl, and the log tail of runs that failed goes to
OUT/logs/. New runs are not started once the output nears the 2 MB cap.
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = "/root/results"
LEGACY_FAMILIES = {"gpu-steplaw", "B-SCHED-gpu", "B-OPT-gpu"}
# byte-identical code of the commit each first-generation family ran with
LEGACY_DIRS = {"gpu-steplaw": "legacy_a6c0b5a8", "B-SCHED-gpu": "legacy_e75920f5", "B-OPT-gpu": "legacy"}
OUT_CAP = 1_700_000


def claim(rid, deadline):
    if os.path.exists(os.path.join(RES, rid, "losses.json")):
        return False
    cp = os.path.join("/root/claims", rid)
    if os.path.exists(cp):
        try:
            if float(open(cp).read().strip() or 0) > time.time():
                return False
        except ValueError:
            pass
        os.remove(cp)
    try:
        fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(deadline + 600).encode())
    os.close(fd)
    return True


def out_size(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def bundle(rid, out):
    d = os.path.join(RES, rid)
    b = {k: json.load(open(os.path.join(d, k + ".json"))) for k in ("config", "losses", "evals", "meta")}
    p = os.path.join(out, "runs", rid + ".json.gz")
    with gzip.open(p + ".tmp", "wt") as f:
        json.dump(b, f)
    os.replace(p + ".tmp", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--fit", type=float, default=1.0, help="start a spec only if est * fit <= minutes left")
    ap.add_argument("--out_copy", default=os.environ.get("MK_EXEC_OUT", "/tmp/out"))
    ap.add_argument("--min_start_minutes", type=float, default=3.0)
    ap.add_argument("--done", default=None, help="run ids already collected on the login side (skipped)")
    ap.add_argument("--stale_after", type=float, default=0,
                    help="unix time; a block that starts later does nothing (its specs were given to other pods)")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    specs, est = [], {}
    for q in a.queue:
        if q.endswith(".json.gz"):
            blk = json.load(gzip.open(q, "rt"))
            specs += blk["specs"]
            est.update(blk.get("est", {}))
        else:
            specs += [json.loads(l) for l in open(q) if l.strip()]
    for d in ("/root/claims", "/root/specs", "/root/logs", os.path.join(a.out_copy, "runs"),
              os.path.join(a.out_copy, "logs")):
        os.makedirs(d, exist_ok=True)
    status = open(os.path.join(a.out_copy, "queue_status.jsonl"), "a")

    def st(**kw):
        status.write(json.dumps(dict(kw, t=round(time.time() - t0, 1))) + "\n")
        status.flush()

    if a.stale_after and time.time() > a.stale_after:
        for s in specs:
            st(run_id=s["run_id"], status="stale")
        print(f"block is stale (started {(time.time() - a.stale_after) / 60:.0f} min after its limit); nothing run")
        return
    done_remote = set(open(a.done).read().split()) if a.done and os.path.exists(a.done) else set()
    pending = []
    for s in specs:
        rid = s["run_id"]
        if rid in done_remote:
            st(run_id=rid, status="already_collected")
        elif os.path.exists(os.path.join(RES, rid, "losses.json")):
            bundle(rid, a.out_copy)  # finished by an earlier block whose output was lost: return it now
            st(run_id=rid, status="done", rc=0, minutes=0.0, recopied=True)
        else:
            pending.append(s)
    print(f"{len(specs)} specs, {len(pending)} pending, k={a.k}, {a.minutes:.0f} min", flush=True)
    running = {}

    def reap():
        for rid, (p, ts, lf) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            lf.close()
            del running[rid]
            try:
                os.remove(os.path.join("/root/claims", rid))
            except FileNotFoundError:
                pass
            done = os.path.exists(os.path.join(RES, rid, "losses.json"))
            logp = os.path.join("/root/logs", rid + ".log")
            tail = open(logp, errors="replace").read().splitlines()[-40:]
            if done:
                bundle(rid, a.out_copy)
                state = "done"
            elif rc == 3:
                state = "checkpointed"
            else:
                state = "failed"
                open(os.path.join(a.out_copy, "logs", rid + ".log"), "w").write("\n".join(tail) + "\n")
            st(run_id=rid, status=state, rc=rc, minutes=round((time.time() - ts) / 60, 2),
               last=tail[-1][-200:] if tail else "")
            print(f"{state} {rid} rc={rc} {(time.time()-ts)/60:.1f} min", flush=True)

    last_report = time.time()
    while pending or running:
        reap()
        left = (deadline - time.time()) / 60
        full = out_size(a.out_copy) > OUT_CAP
        i = 0
        while i < len(pending) and len(running) < a.k and left > a.min_start_minutes and not full:
            s = pending[i]
            e = float(est.get(s["run_id"], 0.0))
            if e * a.fit > left and running:  # does not fit now; maybe a shorter one does
                i += 1
                continue
            if e * a.fit > left * 1.5:  # does not fit even alone
                i += 1
                continue
            pending.pop(i)
            if not claim(s["run_id"], deadline):
                st(run_id=s["run_id"], status="claimed_elsewhere")
                continue
            sp = os.path.join("/root/specs", s["run_id"] + ".json")
            json.dump(dict(s, pack=a.k), open(sp, "w"))
            lf = open(os.path.join("/root/logs", s["run_id"] + ".log"), "a")
            tr = os.path.join(HERE, LEGACY_DIRS.get(s.get("family"), ""), "train.py")
            # a started run may overrun the block by up to 40%: the exec timeout leaves room for that
            mm = max(left * 1.4, e * 1.3) - 1.0
            cmd = [sys.executable, tr, sp, "--max_minutes", f"{mm:.1f}"]
            env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            running[s["run_id"]] = (subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), time.time(), lf)
            print(f"started {s['run_id']} est {e:.1f} min ({len(pending)} left, {left:.0f} min left)", flush=True)
        if not running and (not pending or left <= a.min_start_minutes or full or i >= len(pending)):
            break
        time.sleep(5)
        if time.time() - last_report > 300:  # progress lines for `mk log`
            last_report = time.time()
            for rid in running:
                lines = open(os.path.join("/root/logs", rid + ".log"), errors="replace").read().splitlines()
                prog = [l for l in lines if "step" in l and "Warn" not in l]
                print(f"  {(time.time()-t0)/60:.0f}m {prog[-1][:160] if prog else rid + ' (starting)'}", flush=True)
    for s in pending:
        st(run_id=s["run_id"], status="skipped")
    print(f"block done; {len(pending)} not started; {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
