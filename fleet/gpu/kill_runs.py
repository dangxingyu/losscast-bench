"""Pod side, started in the background by every block: stop runs listed in engine/kill_list.txt (one run id per
line; the file is pod-specific and travels with the workspace snapshot). Each listed run gets a permanent claim
(so no block on this pod starts it) and any train.py process running its spec is killed. Used to stop duplicate
copies of a run (mk has no cancel). python3 kill_runs.py [--watch SECONDS]"""
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = os.path.join(HERE, "kill_list.txt")
    ids = [l.strip() for l in open(p)] if os.path.exists(p) else []
    ids = [i for i in ids if i and not i.startswith("#")]
    if not ids:
        return
    watch = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--watch" else 0
    os.makedirs("/root/claims", exist_ok=True)
    for rid in ids:
        open(os.path.join("/root/claims", rid), "w").write("1e12")
    t0 = time.time()
    while True:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace")
            except OSError:
                continue
            if "train.py" in cmd and any(f"/root/specs/{rid}.json" in cmd for rid in ids):
                try:
                    os.kill(int(pid), signal.SIGKILL)
                    print("killed", pid, flush=True)
                except OSError:
                    pass
        if time.time() - t0 > watch:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
