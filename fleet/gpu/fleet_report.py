"""Login-side: publish checked public runs into the repo and write the operator status.

python fleet_report.py publish   copy public runs that pass the v1 run check (scripts/validate_v1_run.py logic)
                                 from $LOSSCAST_PUBLIC_DIR into $LOSSCAST_REPO/data/train/ and commit them on the
                                 current branch (never pushes). Hidden runs are never touched.
python fleet_report.py status OUT.md   counts for the status file (hidden: counts only).
"""
import collections
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

E = os.environ
PUB, REPO, STATE, PODS = E["LOSSCAST_PUBLIC_DIR"], E["LOSSCAST_REPO"], E["LOSSCAST_STATE"], E["LOSSCAST_PODS"]
PRIV = os.path.join(E["LOSSCAST_PRIVATE_DIR"], "runs")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# strings that must never reach a commit: generic store/home patterns plus site-specific ones from the env
FORBID = re.compile("|".join([r"/scr/", r"/home/", r"s3://", r"gs://"] + [x for x in E.get("LOSSCAST_FORBID", "").split(",") if x]))
AUTHOR = ["-c", "user.name=dangxingyu", "-c", "user.email=3121333815@qq.com"]


def publish():
    from losscast_bench.evaluation.fleet import check_run
    dst_root = os.path.join(REPO, "data", "train")
    new, bad = [], []
    for d in sorted(glob.glob(os.path.join(PUB, "lcv1_*"))):
        rid = os.path.basename(d)
        if rid.endswith(".tmp") or os.path.exists(os.path.join(dst_root, rid)):
            continue
        err, _ = check_run(Path(d))
        meta = json.load(open(os.path.join(d, "meta.json")))
        if err or meta.get("split") != "public" or meta.get("check_errors"):
            bad.append(rid)
            continue
        out = os.path.join(dst_root, rid)
        os.makedirs(out + ".tmp", exist_ok=True)
        for f in ["config.json", "losses.json", "evals.json", "model.py", "optimizer.py"]:
            txt = open(os.path.join(d, f)).read()
            if FORBID.search(txt):
                raise SystemExit(f"internal string in {rid}/{f}")
            open(os.path.join(out + ".tmp", f), "w").write(txt)
        meta = {k: v for k, v in meta.items() if k not in ("collected_from",)}
        txt = json.dumps(meta)
        if FORBID.search(txt):
            raise SystemExit(f"internal string in {rid}/meta.json")
        open(os.path.join(out + ".tmp", "meta.json"), "w").write(txt)
        os.rename(out + ".tmp", out)
        new.append(rid)
    if new:
        lst = os.path.join(STATE, "publish_paths.txt")
        open(lst, "w").write("".join(f"data/train/{r}\n" for r in new))
        subprocess.check_call(["git", "-C", REPO, "add", f"--pathspec-from-file={lst}"])
        fam = collections.Counter(r.split("_")[1] for r in new)
        msg = (f"Fleet data: {len(new)} public runs (" + ", ".join(f"{k} {v}" for k, v in sorted(fam.items())) + ")\n\n"
               "Checked with the v1 run checks (complete eval grid, finite losses, step 0 and final step).\n\n"
               "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
        # commit only these paths (other agents may have staged changes in the same worktree)
        subprocess.check_call(["git", "-C", REPO, *AUTHOR, "commit", "-q", "-m", msg, f"--pathspec-from-file={lst}"])
    print(f"published {len(new)} new runs; {len(bad)} not published (check errors / diverged)")
    return new, bad


def status(out_md):
    st = json.load(open(os.path.join(STATE, "dispatch.json")))
    t = time.time()
    lines = []
    pods = []
    busy = tot = warm = 0
    for p in sorted(glob.glob(os.path.join(PODS, E.get("LOSSCAST_POD_GLOB", "*")))):
        try:
            ps = json.load(open(os.path.join(p, "pod_status.json")))
        except Exception:
            continue
        cards = ps.get("cards") or {}
        b = sum(1 for v in cards.values() if v)
        q = sum(1 for x in ps.get("queue") or [] if "queued" in x)
        w = ps.get("state") == "warm"
        warm += w
        busy += b if w else 0
        tot += len(cards) if w else 0
        pods.append(f"| {os.path.basename(p)} | {ps.get('requested', {}).get('gpu')} | {ps.get('state')} | "
                    f"{b}/{len(cards)} | {q} | {ps.get('epoch')} |")
    hist = st.get("hist", [])
    pub = [h for h in hist if h["split"] == "public"]
    hid = [h for h in hist if h["split"] == "hidden"]
    gpu_fams = ("gpu-sobol", "gpu-steplaw", "B-OPT-gpu", "B-SCHED-gpu")
    nrepo = sum(len(glob.glob(os.path.join(REPO, "data", "train", f"lcv1_{f}_*"))) for f in gpu_fams)
    lines.append(f"# fleetop status ({time.strftime('%Y-%m-%d %H:%M %Z')})\n")
    lines.append(f"Nodes warm {warm}/10, cards busy {busy}/{tot} (warm nodes).  "
                 f"Runs collected this session: **public {len(pub)}**, **hidden {len(hid)}**; "
                 f"GPU-family runs in repo data/train: {nrepo}.\n")
    lines.append("| pod | gpu (granted) | state | cards busy | blocks queued | epoch |\n|---|---|---|---|---|---|")
    lines += pods
    # per hour
    t0 = st.get("t0", t)
    per = collections.defaultdict(lambda: [0, 0])
    for h in hist:
        per[int((h["t"] - t0) // 3600)][0 if h["split"] == "public" else 1] += 1
    lines.append("\nRuns finished per hour since start (public / hidden): " +
                 ", ".join(f"h{k}: {v[0]}/{v[1]}" for k, v in sorted(per.items())) + "\n")
    fam = collections.Counter((h["fam"], h["split"]) for h in hist)
    lines.append("| family | split | runs | check errors | diverged | unstable |\n|---|---|---|---|---|---|")
    for (f, s), n in sorted(fam.items()):
        hs = [h for h in hist if h["fam"] == f and h["split"] == s]
        lines.append(f"| {f} | {s} | {n} | {sum(1 for h in hs if h['errs'])} | {sum(1 for h in hs if h.get('diverged'))} | "
                     f"{sum(1 for h in hs if h.get('unstable'))} |")
    runs = st["runs"]
    c = collections.Counter(r.get("st") for r in runs.values())
    lines.append(f"\nSpec pool: {dict(c)} (pending includes the not-yet-started part of the 4096-config design).")
    blocks = st["blocks"]
    used = lambda b: (b.get("used_min", b["card_min"]) if (b.get("done") or b.get("started_seen")) and not b.get("released") else 0.0)
    open_b = [b for b in blocks if not b.get("done") and not b.get("released")]
    lines.append(f"Blocks: {len(blocks)} launched, {sum(1 for b in blocks if b.get('done'))} returned, "
                 f"{len(open_b)} outstanding; GB200 card-time share hidden (collected + in flight) "
                 f"{__import__('dispatch').hidden_share(st):.2f} (target {E.get('LOSSCAST_HIDDEN_FRAC', '0.2')}).")
    lines.append(f"Time-estimate calibration (observed/estimated): {st.get('calib')}.")
    stuck = []
    for b in open_b:
        age = (t - b["launched"]) / 60
        if age > b["minutes"] * 1.5 + 100:
            stuck.append(f"{b['pod']} {b['eid']} ({age:.0f} min since launch, planned {b['minutes']:.0f})")
    failed = [r for r, x in runs.items() if x.get("st") == "failed"]
    lines.append(f"\nStuck/attention: {len(stuck)} blocks overdue" + (": " + "; ".join(stuck[:8]) if stuck else "") +
                 f"; {len(failed)} specs failed 3x" + (f" (public examples: {[r for r in failed if 'sobol' in r][:3]})" if failed else "") + ".")
    extra = os.path.join(STATE, "notes.md")
    if os.path.exists(extra):
        lines.append("\n" + open(extra).read())
    txt = "\n".join(lines) + "\n"
    open(out_md + ".tmp", "w").write(txt)
    os.replace(out_md + ".tmp", out_md)


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
    elif sys.argv[1] == "status":
        status(sys.argv[2])
