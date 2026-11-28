#!/usr/bin/env python
"""Fleet scheduler for many small LossCast TPU runs on Iris (login node, light CPU: it only calls the Iris CLI).

    python fleet.py fill  SPEC_DIR [SPEC_DIR ...] [--dry]   # submit pending specs into pools with free room
    python fleet.py sync                                    # refresh job states; collect finished/failed runs
    python fleet.py report                                  # live jobs per pool, finished/failed counts

Pools (POOLS below): (name, tpu types, region, chips, peak bf16 FLOP/s per chip, preemptible, live cap). A spec is
placed in the cheapest-wall-time pool that has room, using an estimated wall time from its FLOPs and a measured or
assumed MFU; specs run in order of estimated cost (short first). Each placed spec gets "tpu", "region",
"per_device_parallelism" and "timeout_s" filled in and is written to $LOSSCAST_WORKSPACE/state/placed/. Pools whose
jobs stay unscheduled back off (no new submissions while >= `pending_cap` of our jobs there are still pending).
State: $LOSSCAST_WORKSPACE/state/fleet.json (run_id -> record).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lc_submit as S  # noqa: E402

STATE = S.STATE
FLEET = STATE / "fleet.json"
PLACED = STATE / "placed"
PRIVATE = Path(os.environ["LOSSCAST_PRIVATE_DIR"]) if os.environ.get("LOSSCAST_PRIVATE_DIR") else None


def placed_dir(spec):
    """Hidden (split_dir private) specs and curves stay under the private directory only."""
    if spec.get("split_dir") == "private":
        if PRIVATE is None:
            sys.exit("set LOSSCAST_PRIVATE_DIR for hidden specs")
        return PRIVATE / "placed"
    return PLACED
VOCAB, SEQ = 128256, 4096
END_BY = float(os.environ.get("LOSSCAST_END_BY", "0"))  # unix time; do not start runs that cannot finish by then

# name: tpu, region, chips, peak/chip, preemptible, cap (live jobs), pending_cap (max pending before backing off),
#       pdp (max sequences per chip per microbatch)
SUB = "nemotron_sub"
POOLS = {
    "c2-v4-8": {"tpu": "v4-8", "region": "us-central2", "chips": 4, "peak": 275e12, "preemptible": None, "cap": 30, "pending_cap": 8, "pdp": 4},
    "c2-v4-16": {"tpu": "v4-16", "region": "us-central2", "chips": 8, "peak": 275e12, "preemptible": None, "cap": 10, "pending_cap": 4, "pdp": 4},
    "c2-v4-32": {"tpu": "v4-32", "region": "us-central2", "chips": 16, "peak": 275e12, "preemptible": None, "cap": 10, "pending_cap": 4, "pdp": 4},
    "c2-v4-64": {"tpu": "v4-64", "region": "us-central2", "chips": 32, "peak": 275e12, "preemptible": None, "cap": 8, "pending_cap": 8, "pdp": 4, "only": True},
    "c2-v4p-8": {"tpu": "v4-8", "region": "us-central2", "chips": 4, "peak": 275e12, "preemptible": True, "cap": 20, "pending_cap": 4, "pdp": 4},
    "c2-v4p-16": {"tpu": "v4-16", "region": "us-central2", "chips": 8, "peak": 275e12, "preemptible": True, "cap": 10, "pending_cap": 3, "pdp": 4},
    # preemptible pools outside us-central2: stratified data subset (copied in-region), Iris picks the region
    "v5p-8": {"tpu": "v5p-8", "regions": ["us-central1", "us-east5"], "chips": 4, "peak": 459e12, "preemptible": True, "cap": 30, "pending_cap": 8, "pdp": 8, "data_mix": SUB},
    "v5p-16": {"tpu": "v5p-16", "regions": ["us-central1", "us-east5"], "chips": 8, "peak": 459e12, "preemptible": True, "cap": 15, "pending_cap": 4, "pdp": 8, "data_mix": SUB},
    "v5p-32": {"tpu": "v5p-32", "regions": ["us-central1", "us-east5"], "chips": 16, "peak": 459e12, "preemptible": True, "cap": 6, "pending_cap": 3, "pdp": 8, "data_mix": SUB},
    "v5p-64": {"tpu": "v5p-64", "regions": ["us-central1", "us-east5"], "chips": 32, "peak": 459e12, "preemptible": True, "cap": 4, "pending_cap": 2, "pdp": 8, "data_mix": SUB},
    "v6e-16": {"tpu": "v6e-16", "regions": ["us-east1", "us-east5", "europe-west4"], "chips": 16, "peak": 918e12, "preemptible": True, "cap": 6, "pending_cap": 3, "pdp": 4, "data_mix": SUB, "memory": "40GB"},
    "v6e-8": {"tpu": "v6e-8", "regions": ["us-east1", "us-east5", "europe-west4"], "chips": 8, "peak": 918e12, "preemptible": True, "cap": 25, "pending_cap": 8, "pdp": 4, "data_mix": SUB},
    "v6e-4": {"tpu": "v6e-4", "regions": ["us-east1", "us-east5", "europe-west4"], "chips": 4, "peak": 918e12, "preemptible": True, "cap": 25, "pending_cap": 8, "pdp": 4, "data_mix": SUB},
    "v5e-8": {"tpu": "v5litepod-8", "regions": ["us-west4", "europe-west4"], "chips": 8, "peak": 197e12, "preemptible": True, "cap": 10, "pending_cap": 4, "pdp": 2, "data_mix": SUB},
    "v5e-4": {"tpu": "v5litepod-4", "regions": ["us-west4", "europe-west4"], "chips": 4, "peak": 197e12, "preemptible": True, "cap": 10, "pending_cap": 4, "pdp": 2, "data_mix": SUB},
    "c2-v4-16-sub": {"tpu": "v4-16", "region": "us-central2", "chips": 8, "peak": 275e12, "preemptible": None, "cap": 6, "pending_cap": 6, "pdp": 4, "data_mix": SUB, "only": True},
    "c2-v4-8-sub": {"tpu": "v4-8", "region": "us-central2", "chips": 4, "peak": 275e12, "preemptible": None, "cap": 6, "pending_cap": 6, "pdp": 4, "data_mix": SUB, "only": True},
}
for _k, _v in json.loads(os.environ.get("LOSSCAST_POOL_OVERRIDES") or "{}").items():  # e.g. {"v5p-8": {"cap": 0}}
    POOLS.setdefault(_k, {}).update(_v)


def load():
    return json.loads(FLEET.read_text()) if FLEET.exists() else {}


def save(st):
    tmp = FLEET.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.rename(FLEET)


def nonembed(m):
    d, L, f = m["hidden_dim"], m["num_layers"], m["intermediate_dim"]
    return L * (4 * d * d + 3 * d * f + 2 * d) + d


def flops(spec):
    m, t = spec["model"], spec["train"]
    d, L = m["hidden_dim"], m["num_layers"]
    per_tok = (6 * (nonembed(m) + d * VOCAB) + 12 * L * d * t["seq_len"]) * 4 / 3
    tokens = t["batch_size"] * t["seq_len"] * t["num_train_steps"]
    n_eval = t["num_train_steps"] // t["steps_per_eval"]
    eval_tok = 2.1e6 * len(spec.get("eval_sets", [])) / 3 * n_eval
    return per_tok * (tokens + eval_tok / 4)


def mfu(spec, pool):
    d = spec["model"]["hidden_dim"]
    m = 0.15 if d >= 512 else 0.11 if d >= 384 else 0.08
    # many chips with few sequences each are less efficient
    per_chip = spec["train"]["batch_size"] / pool["chips"]
    if per_chip < 4:
        m *= 0.7
    gen = pool["tpu"].split("-")[0]
    m *= {"v5p": 1.6, "v4": 1.0}.get(gen, 1.0)  # measured 2026-11-26: v5p-8 0.17-0.19, v4-16 0.10 (d384)
    return m * pool.get("mfu_scale", 1.0) * float(os.environ.get("LOSSCAST_MFU_SCALE", "1.0"))


def est_hours(spec, pool):
    return flops(spec) / (pool["chips"] * pool["peak"] * mfu(spec, pool)) / 3600 + 0.25  # + startup/compile


def fits(spec, pool):
    b = spec["train"]["batch_size"]
    return b % pool["chips"] == 0


def place(spec, pname):
    pool = POOLS[pname]
    s = dict(spec)
    b, c = s["train"]["batch_size"], pool["chips"]
    per_chip = b // c
    pdp = max(d for d in range(1, pool["pdp"] + 1) if per_chip % d == 0)
    s["train"] = {**s["train"], "per_device_parallelism": pdp, "per_device_eval_parallelism": pool["pdp"]}
    s["tpu"] = pool["tpu"]
    if pool.get("regions"):  # placed by Iris in any of these regions; data and checkpoints resolved in-region
        s["region"], s["regions"] = "any", pool["regions"]
    else:
        s["region"] = pool["region"]
    if pool.get("data_mix"):
        s["data_mix"] = pool["data_mix"]
    if pool.get("preemptible") is not None:
        s["preemptible"] = pool["preemptible"]
    h = est_hours(spec, pool)
    s["timeout_s"] = int(min(16, max(2, 3 * h + 1)) * 3600)
    s["max_retries"] = 6 if pool.get("preemptible") else 2
    s["pool"], s["est_hours"] = pname, round(h, 2)
    if pool.get("memory"):
        s["memory"] = pool["memory"]
    s["fleet_commit"], s["design"] = S.fleet_hash(), spec.get("design", "A-MARIN-NCC-fleet" if spec.get("split_dir") == "public" else "A-MARIN-NCC")
    return s


def live_by_pool(st):
    out = {p: {"live": 0, "pending": 0} for p in POOLS}
    for r in st.values():
        if r.get("state") in S.LIVE and r.get("pool") in out:
            out[r["pool"]]["live"] += 1
            if r["state"] == "pending":
                out[r["pool"]]["pending"] += 1
    return out


def sync(st=None, verbose=True):
    st = st if st is not None else load()
    jobs = {name: (state, err) for name, state, err in S.our_jobs()}
    changed = []
    for rid, r in st.items():
        if r.get("state") in ("collected", "abandoned"):
            continue
        j = jobs.get(r["job"])
        if j is None:
            continue
        if j[0] != r.get("state"):
            r["state"], r["err"] = j[0], j[1][:300]
            r.setdefault("history", []).append([time.time(), j[0]])
            if j[0] == "running" and "started" not in r:
                r["started"] = time.time()
            changed.append((rid, j[0]))
    save(st)
    if verbose:
        for rid, s in changed:
            print("state", rid, s)
    return st


def requeue_failed(st, max_tries=2):
    """Failed runs (not cancelled by us) are logged to failed.jsonl and dropped from the state so that fill
    re-places them (new job name suffix), at most max_tries failures per run."""
    fpath = STATE / "failed.jsonl"
    seen = {}
    if fpath.exists():
        for line in open(fpath):
            seen[json.loads(line)["run_id"]] = seen.get(json.loads(line)["run_id"], 0) + 1
    for rid, r in list(st.items()):
        if r.get("state") == "failed" or (r.get("state") == "killed" and "user" not in (r.get("err") or "")):
            with open(fpath, "a") as f:
                f.write(json.dumps({"run_id": rid, **r, "time": time.time()}) + "\n")
            if seen.get(rid, 0) + 1 < max_tries:
                del st[rid]
                print("requeue", rid, r["pool"], (r.get("err") or "")[:120])
            else:
                r["state"] = "abandoned"
                print("abandon", rid, r["pool"], (r.get("err") or "")[:120])
    save(st)


def fill(spec_dirs, dry=False):
    st = sync(verbose=False)
    requeue_failed(st)
    specs = []
    for d in spec_dirs:
        for p in sorted(Path(d).glob("*.json")):
            spec = json.loads(p.read_text())
            if spec["run_id"] in st:
                continue
            specs.append((flops(spec), str(p), spec))
    # hidden first, then cost order; the large / long block of round 2 (thin region) counts a tenth of its cost
    specs.sort(key=lambda x: (x[2].get("split_dir") != "private", x[0] / (10 if x[2].get("sobol_index", 0) >= 2048 else 1)))
    mix_of_config = {}  # config_id -> data mix its placed seeds use (both seeds of a config share one data source)
    for r in st.values():
        if r.get("config_id") and r.get("data_mix"):
            mix_of_config[r["config_id"]] = r["data_mix"]
    occ = live_by_pool(st)
    total_live = sum(v["live"] for v in occ.values())
    live_rows = [r for r in S.our_jobs() if r[1] in S.LIVE]
    n_prior = {}
    if (STATE / "submissions.jsonl").exists():
        for line in open(STATE / "submissions.jsonl"):
            rr = json.loads(line)
            n_prior[rr["run_id"]] = n_prior.get(rr["run_id"], 0) + 1
    n_sub = 0
    todo = []
    for fl, path, spec in specs:
        if total_live >= S.MAX_LIVE:
            break
        # candidate pools with room, by estimated wall time
        cands = []
        for pname, pool in POOLS.items():
            o = occ[pname]
            if o["live"] >= pool["cap"] or (o["pending"] >= pool["pending_cap"] and not spec.get("force")) or not fits(spec, pool):
                continue
            if spec.get("pools") and pname not in spec["pools"]:
                continue
            if pool.get("only") and pname not in spec.get("pools", []):
                continue  # pools reserved for specs that name them
            want = mix_of_config.get(spec.get("config_id"))
            if want and pool.get("data_mix", spec.get("data_mix")) != want:
                continue
            h = est_hours(spec, pool)
            if END_BY and time.time() + h * 3600 > END_BY:
                continue
            if h > float(os.environ.get("LOSSCAST_MAX_HOURS", "6")):
                continue
            if fl < pool.get("min_flops", 0):
                continue  # big slices are kept for big runs (small runs waste them: few sequences per chip)
            # spread over every pool with room: most free pending room first, then shorter wall time
            room = (pool["pending_cap"] - o["pending"]) / pool["pending_cap"]
            cands.append((-round(room, 1), h * (1 + 0.15 * pool["chips"] / 4), pname))
        if not cands:
            continue
        cands.sort()
        pname = cands[0][-1]
        s = place(spec, pname)
        pdir = placed_dir(spec)
        pdir.mkdir(parents=True, exist_ok=True)
        pp = pdir / f"{spec['run_id']}.json"
        pp.write_text(json.dumps(s, indent=1))
        if dry:
            print("would place", spec["run_id"], pname, s["est_hours"], "h")
            occ[pname]["live"] += 1; occ[pname]["pending"] += 1; total_live += 1
            continue
        prior = n_prior.get(spec["run_id"], 0)
        suffix = f"r{prior}" if prior else ""
        todo.append((spec, s, pp, pname, path, suffix))
        mix_of_config[spec.get("config_id")] = s.get("data_mix")
        occ[pname]["live"] += 1; occ[pname]["pending"] += 1; total_live += 1
    # submit in parallel (each `iris job run` packs and uploads the bundle: ~8 s, mostly waiting)
    from concurrent.futures import ThreadPoolExecutor
    S.make_bundle()
    with ThreadPoolExecutor(int(os.environ.get("LOSSCAST_SUBMIT_THREADS", "6"))) as ex:
        rcs = list(ex.map(lambda t: S.submit(str(t[2]), live=live_rows, suffix=t[5]), todo))
    for (spec, s, pp, pname, path, suffix), rc in zip(todo, rcs):
        if rc == 0:
            st[spec["run_id"]] = {"job": S.PREFIX + spec["run_id"] + (f"-{suffix}" if suffix else ""), "pool": pname, "spec": str(pp), "src": path,
                                  "state": "pending", "submitted": time.time(), "est_hours": s["est_hours"],
                                  "split": spec.get("split_dir", "public"), "config_id": spec.get("config_id"),
                                  "data_mix": s.get("data_mix")}
            n_sub += 1
        else:
            print("submit failed", spec["run_id"], rc)
            occ[pname]["live"] -= 1; occ[pname]["pending"] -= 1; total_live -= 1
    save(st)
    print(f"submitted {n_sub}; live now {total_live}; pools {json.dumps(occ)}")


def family_of(spec):
    """The stratified-subset data source is its own family (2026-11-27 03:00: paired full-vs-subset runs show the
    subset 0.006-0.05 nats lower in c4_en loss at the same config and seed, beyond the seed spread)."""
    fam = spec.get("family", "A-MARIN-NCC")
    return fam + "S" if spec.get("data_mix") == SUB and fam == "A-MARIN-NCC" else fam


def collect_done(st=None):
    """Collect curves of succeeded runs, assemble run dirs (public -> PUBLIC_OUT, hidden -> PRIVATE), validate."""
    st = st if st is not None else sync(verbose=False)
    pub_out = Path(os.environ["LOSSCAST_PUBLIC_OUT"])
    repo = Path(os.environ["LOSSCAST_REPO"])
    new = []
    for rid, r in st.items():
        if r.get("state") != "succeeded" or r.get("collected"):
            continue
        hidden = r.get("split") == "private"
        cdir = (PRIVATE / "curves") if hidden else (STATE / "curves")
        try:
            curve = S.collect(rid, job=r["job"], out_dir=cdir)
        except Exception as e:
            print("collect failed", rid, repr(e)[:200]); continue
        spec = json.loads(Path(r["spec"]).read_text())
        n_exp = spec["train"]["num_train_steps"] // spec["train"]["steps_per_eval"]
        if len(curve["eval"]) < n_exp and r.get("store_eval"):
            # evals whose log line was lost: take them from the run's curve.json in the store (fetch_curves job)
            for k, v in r["store_eval"].items():
                curve["eval"].setdefault(k, {"run_id": rid, "step": int(k), **v, "from_store": True})
            curve["eval"] = dict(sorted(curve["eval"].items(), key=lambda kv: int(kv[0])))
            (cdir / f"{rid}.curve.json").write_text(json.dumps(curve, indent=1))
        if len(curve["eval"]) < n_exp:
            print(f"incomplete curve {rid}: {len(curve['eval'])}/{n_exp} evals; fetching the store copy")
            r["need_fetch"] = True
            r["collect_tries"] = r.get("collect_tries", 0) + 1
            if r["collect_tries"] >= 6:
                r["collected"] = "incomplete"
            continue
        curve["marin_commit"] = (curve.get("LOSSCAST_START") or {}).get("marin_commit") or "7f11f92f2da1dccdce2e05d3dfdb9dc9c3627b78"
        out_root = PRIVATE if hidden else pub_out
        done = subprocess.run([sys.executable, str(HERE / "assemble.py"), r["spec"], str(cdir / f"{rid}.curve.json"),
                               str(out_root), "--family", family_of(spec),
                               "--split", "hidden" if hidden else "public"], capture_output=True, text=True)
        line = (done.stdout.strip().splitlines() or [""])[-1]
        if done.returncode != 0 or "errors: []" not in line:
            print("assemble problem", rid, line, done.stderr[-300:]); r["collected"] = "assemble_error"; r["assemble"] = line; continue
        run_dir = line.split()[0]
        r["run_dir"], r["collected"] = run_dir, time.time()
        if not hidden:
            v = subprocess.run([sys.executable, str(repo / "scripts/validate_contribution.py"), "--run-id", run_dir,
                                "--run-dir", str(pub_out / run_dir)], capture_output=True, text=True, cwd=repo)
            r["valid"] = v.returncode == 0
            if not r["valid"]:
                print("validator FAIL", run_dir, (v.stdout + v.stderr)[-400:])
        new.append((rid, run_dir, r.get("valid")))
        save(st)
    save(st)
    fetch_store_curves(st)
    for x in new:
        print("collected", *x)
    return new


def fetch_store_curves(st):
    """Submit one CPU job per split for runs whose log lost eval lines; read finished fetch jobs back."""
    fj = STATE / "fetch_jobs.json"
    jobs = json.loads(fj.read_text()) if fj.exists() else {}
    states = {n: s for n, s, e in S.our_jobs("losscast-tpufleet-fetch")}
    for name, info in list(jobs.items()):
        if states.get(name) == "succeeded":
            text = S.iris("job", "logs", S.USER + name, "--max-lines", "100000", "--substring", "LOSSCAST_CURVE", timeout=240).stdout
            for line in text.splitlines():
                i = line.find("LOSSCAST_CURVE ")
                if i < 0:
                    continue
                d = json.loads(line[i + 15:])
                r = st.get(d["run_id"])
                if r is not None:
                    r["store_eval"] = {k: {kk: vv for kk, vv in v.items() if kk.startswith("eval/")} for k, v in d["eval"].items()}
                    r.pop("need_fetch", None)
            del jobs[name]
        elif states.get(name) in ("failed", "killed") or (name not in states and time.time() - info["t"] > 1800):
            del jobs[name]
    pending = {rid for info in jobs.values() for rid in info["runs"]}
    for split in ("public", "private"):
        want = [rid for rid, r in st.items() if r.get("need_fetch") and r.get("split") == split and rid not in pending]
        if not want:
            continue
        name = f"losscast-tpufleet-fetch-{split}-{int(time.time())}"
        env = {r: v["data"] for r, v in S.REGIONS.items()}
        done = subprocess.run([S.IRIS, "--cluster", "marin", "job", "run", "--no-wait", "--job-name", name, "--region",
                               S.need("LOSSCAST_TPU_REGION"), "--cpu", "1", "--memory", "3GB", "--priority", "batch",
                               "--timeout", "1800", "--secret-behavior", "isolate", "--sync-package", "marin-levanter",
                               "-e", "LOSSCAST_REGION_BUCKETS", json.dumps(env), "-e", "LOSSCAST_STORE_PREFIX",
                               S.need("LOSSCAST_STORE_PREFIX"), "--", "python", "-m", "losscast_tpu.fetch_curves", split, *want],
                              cwd=S.make_bundle()[0], env={**os.environ, "PYTHONPATH": S.BELAY}, capture_output=True, text=True, timeout=600)
        if done.returncode == 0:
            jobs[name] = {"runs": want, "t": time.time()}
            print("fetch job", name, len(want))
    fj.write_text(json.dumps(jobs))
    save(st)


def report():
    st = sync(verbose=False)
    occ = live_by_pool(st)
    from collections import Counter
    c = Counter((r.get("split"), r.get("state")) for r in st.values())
    print(json.dumps(occ))
    for k, v in sorted(c.items(), key=str):
        print(k, v)


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "fill":
        fill([a for a in args if not a.startswith("--")], dry="--dry" in args)
    elif cmd == "sync":
        sync()
    elif cmd == "collect":
        collect_done()
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
