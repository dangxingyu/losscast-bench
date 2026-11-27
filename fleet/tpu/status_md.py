"""Write shared/status/tpufleet.md from the fleet state (no hidden configs or losses: counts only).

    python status_md.py OUT.md NOTES.md
"""
import collections
import json
import os
import sys
import time
from pathlib import Path

STATE = Path(os.environ["LOSSCAST_WORKSPACE"]) / "state" / "fleet.json"


def main():
    out, notes = Path(sys.argv[1]), Path(sys.argv[2])
    st = json.loads(STATE.read_text())
    now = time.time()
    live = collections.Counter()
    pend = collections.Counter()
    hw = collections.Counter()
    fin = {"public": [], "private": []}
    fails = []
    for rid, r in st.items():
        s = r.get("state")
        if s in ("pending", "running", "building", "assigned"):
            live[r["pool"]] += 1
            if s == "pending":
                pend[r["pool"]] += 1
        if r.get("collected") and isinstance(r["collected"], float):
            fin[r["split"]].append(r["collected"])
            hw[r["pool"]] += 1
        if s in ("failed", "killed") and not r.get("retried_as") and not r.get("cancelled_by_me"):
            fails.append((rid if r["split"] == "public" else "(hidden)", r["pool"], (r.get("err") or "")[:90]))
    lines = [f"# tpufleet status (updated {time.strftime('%H:%M PST %m-%d')})", ""]
    lines.append(f"Runs finished and assembled (cumulative): **public {len(fin['public'])}**, **hidden {len(fin['private'])}**. "
                 f"Live jobs: {sum(live.values())} ({sum(pend.values())} pending).")
    lines.append("")
    lines.append("| pool | live | of which pending | finished |")
    lines.append("|---|---|---|---|")
    for p in sorted(set(live) | set(hw)):
        lines.append(f"| {p} | {live[p]} | {pend[p]} | {hw[p]} |")
    lines.append("")
    hours = collections.Counter()
    for split, ts in fin.items():
        for t in ts:
            hours[(time.strftime("%m-%d %H:00", time.localtime(t)), split)] += 1
    lines.append("Finished per hour (PST): " + ", ".join(
        f"{h}: {hours[(h, 'public')]}p/{hours[(h, 'private')]}h" for h in sorted({h for h, _ in hours})))
    lines.append("")
    lines.append(f"Failures not yet retried ({len(fails)}):")
    for f in fails[:25]:
        lines.append(f"- {f[0]} [{f[1]}] {f[2]}")
    lines.append("")
    if notes.exists():
        lines.append(notes.read_text())
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
