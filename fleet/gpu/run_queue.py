"""Pack many runs onto one GPU: run a queue of specs with K concurrent train.py processes.

Usage: python run_queue.py QUEUE.jsonl [QUEUE2.jsonl ...] [--k 3] [--minutes 55] [--out_copy $MK_EXEC_OUT]

Several queues are worked in the order given. Blocks on different GPUs may share queues: a run is
taken only if it has no result, no live claim (/root/claims/RUN_ID, O_EXCL, expires at the block
deadline) and its log was not written in the last 10 min (protects against older blocks without claims).

QUEUE.jsonl: one benchmark spec per line (see make_queue.py). Runs whose result already
exists in /root/results are skipped (idempotent re-runs after preemption). A run started
before the deadline gets `--max_minutes` = time left, and is checkpointed and resumed
by the next job if it cannot finish. Each finished run directory (config.json,
losses.json, extra_losses.json, run_log.json) is copied to OUT_COPY/runs/RUN_ID and a
status line appended to OUT_COPY/queue_status.jsonl.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = "/root/results"


def claim(rid, deadline):
    if os.path.exists(os.path.join(RES, rid, "losses.json")):
        return False
    logp = os.path.join("/root/logs", rid + ".log")
    if os.path.exists(logp) and time.time() - os.path.getmtime(logp) < 600:
        lines = [l for l in open(logp, errors="replace").read().splitlines() if l.strip()]
        last = lines[-1] if lines else ""
        if not any(x in last for x in ("checkpointed", "DONE", "Error", "already done")):
            return False  # a process (possibly an older block without claims) is writing this log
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
    os.write(fd, str(deadline + 300).encode())
    os.close(fd)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--out_copy", default=os.environ.get("MK_EXEC_OUT", "/tmp/out"))
    ap.add_argument("--min_start_minutes", type=float, default=4.0,
                    help="do not start a new run with less than this many minutes left")
    ap.add_argument("--recopy", action="store_true", help="also copy runs finished by earlier jobs")
    ap.add_argument("--done", default=None,
                    help="file with run ids already finished and collected on the login side (one per line); "
                         "skipped even if this pod has no record of them (a replaced pod starts empty)")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    specs = [json.loads(l) for q in a.queue for l in open(q) if l.strip()]
    os.makedirs("/root/claims", exist_ok=True)
    os.makedirs("/root/specs", exist_ok=True)
    os.makedirs(os.path.join(a.out_copy, "runs"), exist_ok=True)
    os.makedirs(os.path.join(a.out_copy, "logs"), exist_ok=True)
    status = open(os.path.join(a.out_copy, "queue_status.jsonl"), "a")
    done_remote = set(open(a.done).read().split()) if a.done and os.path.exists(a.done) else set()
    pending = [s for s in specs if not os.path.exists(os.path.join(RES, s["run_id"], "losses.json"))
               and s["run_id"] not in done_remote]
    for s in specs if a.recopy else []:  # optionally return results finished by earlier jobs
        if os.path.exists(os.path.join(RES, s["run_id"], "losses.json")):
            shutil.copytree(os.path.join(RES, s["run_id"]), os.path.join(a.out_copy, "runs", s["run_id"]),
                            dirs_exist_ok=True)
    print(f"{len(specs)} specs, {len(pending)} pending", flush=True)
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
            if done:
                shutil.copytree(os.path.join(RES, rid), os.path.join(a.out_copy, "runs", rid), dirs_exist_ok=True)
            logp = os.path.join("/root/logs", rid + ".log")
            tail = open(logp).read().splitlines()[-40:]
            open(os.path.join(a.out_copy, "logs", rid + ".log"), "w").write("\n".join(tail) + "\n")
            status.write(json.dumps(dict(run_id=rid, rc=rc, done=done, minutes=(time.time() - ts) / 60)) + "\n")
            status.flush()
            print(f"finished {rid} rc={rc} done={done} {(time.time()-ts)/60:.1f} min", flush=True)

    os.makedirs("/root/logs", exist_ok=True)
    last_report = time.time()
    while pending or running:
        reap()
        left = (deadline - time.time()) / 60
        while pending and len(running) < a.k and left > a.min_start_minutes:
            s = pending.pop(0)
            if not claim(s["run_id"], deadline):
                print(f"skip {s['run_id']} (done, claimed or running elsewhere)", flush=True)
                continue
            sp = os.path.join("/root/specs", s["run_id"] + ".json")
            json.dump(dict(s, pack=a.k), open(sp, "w"))
            lf = open(os.path.join("/root/logs", s["run_id"] + ".log"), "a")
            cmd = [sys.executable, os.path.join(HERE, "train.py"), sp, "--max_minutes", f"{left - 1.0:.1f}"]
            env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            running[s["run_id"]] = (subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env), time.time(), lf)
            print(f"started {s['run_id']} ({len(pending)} left)", flush=True)
        if not running and (not pending or left <= a.min_start_minutes):
            break
        time.sleep(5)
        if time.time() - last_report > 300:  # progress lines for `mk log`
            last_report = time.time()
            for rid in running:
                lines = open(os.path.join("/root/logs", rid + ".log")).read().splitlines()
                prog = [l for l in lines if "step" in l and "Warn" not in l]
                print(f"  {(time.time()-t0)/60:.0f}m {prog[-1] if prog else rid + ' (starting)'}", flush=True)
    print(f"queue done; {len(pending)} not started; {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
