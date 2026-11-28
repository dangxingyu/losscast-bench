"""Login-side fleet operator: keep every card of every pod busy with packed blocks, collect what returns.

One cycle (`python dispatch.py cycle`, run every few minutes by `python dispatch.py loop`):
  1. read each pod's pod_status.json (warm?, cards, epoch);
  2. for every block whose exec has a result: unpack OUT/runs/*.json.gz, run the DATA_FLEET checks, route
     public runs to $LOSSCAST_PUBLIC_DIR/<run_id>/ and hidden runs to $LOSSCAST_PRIVATE_DIR/runs/<run_id>/
     (with model.py / optimizer.py of the recorded commit), and return unfinished specs to the pending pool
     (a checkpointed run keeps an affinity to its pod, where its checkpoint is);
  3. top up every pod to (cards + extra) outstanding blocks: a block is a list of specs for one card, packed
     K-wide, sized by a FLOP-based time estimate calibrated on returned runs; hidden blocks (first-generation
     families, GB200 only) are chosen whenever their share of GB200 card time is below HIDDEN_FRAC;
  4. write a status summary.
Specs travel inside the job command (gzip+base64); queues and the hidden design never enter a pod workspace.
State: $LOSSCAST_STATE/dispatch.json. Paths: LOSSCAST_PODS (directory of pod run dirs, each with bin/mk),
LOSSCAST_QUEUES (public queues), LOSSCAST_PUBLIC_DIR, LOSSCAST_PRIVATE_DIR (hidden queue + runs), LOSSCAST_REPO.
"""
import base64
import glob
import gzip
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time

E = os.environ
PODS = E["LOSSCAST_PODS"]
QUEUES = E["LOSSCAST_QUEUES"]
PUB = E["LOSSCAST_PUBLIC_DIR"]
PRIVROOT = E["LOSSCAST_PRIVATE_DIR"]
PRIV = os.path.join(PRIVROOT, "runs")
REPO = E["LOSSCAST_REPO"]
STATE = E["LOSSCAST_STATE"]
EXTRA_DONE = [p for p in E.get("LOSSCAST_EXTRA_DONE", "").split(":") if p]  # earlier collections
HIDDEN_FRAC = float(E.get("LOSSCAST_HIDDEN_FRAC", "0.2"))
LEGACY = {"gpu-steplaw", "B-SCHED-gpu", "B-OPT-gpu"}
V = 50304

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def now():
    return time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- specs and estimates
def load_specs():
    specs, prio = {}, {}
    order = 0
    for q in sorted(glob.glob(os.path.join(QUEUES, "*.jsonl"))):
        for l in open(q):
            s = json.loads(l)
            specs[s["run_id"]] = s
            order += 1
            prio[s["run_id"]] = [1, order]
    hq = os.path.join(PRIVROOT, "design", "queue_hidden_ext.jsonl")
    hp = json.load(open(os.path.join(PRIVROOT, "design", "queue_hidden_ext_prio.json")))
    for l in open(hq):
        s = json.loads(l)
        specs[s["run_id"]] = s
        order += 1
        prio[s["run_id"]] = [hp[s["run_id"]], order]
    # short runs first: the cheap first-generation public runs and the short ones of the first 1024 Sobol configs
    nso = 0
    for rid, s in specs.items():
        if s["split_hint"] != "public":
            continue
        if s["family"] in LEGACY or (s["family"] == "gpu-sobol" and prio[rid][1] <= 1280
                                      and card_minutes(s, "GB200", {}) <= 8):
            prio[rid][0] = 0
    prio = {k: tuple(v) for k, v in prio.items()}
    return specs, prio


def nflop(s):
    m = s["model"]
    d, L, ff = m["d_model"], m["n_layers"], m["d_ff"]
    gated = m.get("activation", "swiglu") == "swiglu"
    blk = L * (4 * d * d + (3 if gated else 2) * d * ff)
    return blk + V * d  # lm_head matmul (tied or not); the input embedding is a lookup


def card_minutes(s, hw, calib):
    """Estimated minutes of one card running this spec alone at the card's packed throughput."""
    n = nflop(s)
    D = s["data"]["tokens_total"]
    nev = s["schedule"]["total_steps"] // s["eval_interval"] + 2
    fl = 6 * n * D + nev * 2 * s["data"].get("eval_tokens", 2 ** 21) * 2 * n
    eff = 8.9e14 * min(1.05, (n / 2e8) ** 0.25)
    if hw == "H100":
        eff *= 0.42
    return fl / eff / 60 * calib.get(hw, 1.0)


def overhead_minutes(s, hw):
    """Host-side time per run (python optimizer loop over tensors, launches, one loss sync per step):
    a run cannot be faster than this however lightly the card is loaded."""
    L = s["model"]["n_layers"]
    nt = 9 * L + 3
    per = 0.004 + 8e-5 * nt
    if hw == "H100":
        per *= 1.3
    return s["schedule"]["total_steps"] * per / 60


def run_minutes(s, hw, calib, k):
    """Estimated wall minutes of the run when packed k-wide (incl. ~1.5 min compile)."""
    return max(card_minutes(s, hw, calib) * k, overhead_minutes(s, hw) * calib.get(hw, 1.0)) + 1.5


def pack_k(s, hw):
    n = nflop(s)
    if s["family"] in LEGACY and n > 250e6:
        return 2
    if hw == "H100":  # 80 GB: logits of a 64k-token micro-batch are ~13 GB per process
        return 3 if n < 40e6 else 2
    if n < 40e6:
        return 4
    if n < 100e6:
        return 3
    return 2


# ---------------------------------------------------------------- state
def load_state():
    p = os.path.join(STATE, "dispatch.json")
    if os.path.exists(p):
        return json.load(open(p))
    return {"runs": {}, "blocks": [], "calib": {"GB200": 1.0, "H100": 1.0}, "seq": 0, "hist": []}


def save_state(st):
    p = os.path.join(STATE, "dispatch.json")
    json.dump(st, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def collected_ids():
    ids = set()
    for d in [PUB, PRIV] + EXTRA_DONE:
        if os.path.isdir(d):
            ids |= {x for x in os.listdir(d) if x.startswith("lcv1_")}
    return ids


# ---------------------------------------------------------------- pods
def pods():
    out = {}
    for p in sorted(glob.glob(os.path.join(PODS, E.get("LOSSCAST_POD_GLOB", "*")))):
        name = os.path.basename(p)
        try:
            ps = json.load(open(os.path.join(p, "pod_status.json")))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        cards = ps.get("cards")
        hw = "H100" if "H100" in (ps.get("requested", {}).get("gpu") or "") else "GB200"
        req = ps.get("requested", {}).get("gpu", "x1")
        try:
            tmo = float(json.load(open(os.path.join(p, "run.json")))["pod"].get("timeout_s", 21600))
        except Exception:
            tmo = 21600.0
        out[name] = dict(dir=p, beat=ps.get("heartbeat_ts") or 0, warm=ps.get("state") == "warm", timeout_s=tmo, ncards=len(cards) if cards else 0,
                         req_cards=int(req.split("x")[-1]) if "x" in req else 1, hw=hw, epoch=ps.get("epoch"),
                         tasks=ps.get("tasks") or {}, state=ps.get("state"))
    return out


def mk(pod, *args, timeout=120):
    r = subprocess.run([os.path.join(pod["dir"], "bin", "mk"), *args], capture_output=True, text=True,
                       timeout=timeout, cwd=os.path.join(pod["dir"], "workspace"))
    return r.returncode, r.stdout + r.stderr


# ---------------------------------------------------------------- collection
_code = {}


def code_at(commit):
    if commit not in _code:
        files = {}
        for f in ["model.py", "optimizer.py", "train.py"]:
            files[f] = subprocess.check_output(["git", "-C", REPO, "show", f"{commit}:fleet/gpu/{f}"])
        h = hashlib.sha256(b"".join(files[f] for f in ["model.py", "optimizer.py", "train.py"])).hexdigest()[:16]
        _code[commit] = (files, h)
    return _code[commit]


def commit_for_hash(h):
    revs = subprocess.check_output(["git", "-C", REPO, "log", "--all", "--format=%H", "--", "fleet/gpu"]).decode().split()
    for r in revs:
        try:
            if code_at(r)[1] == h:
                return r
        except subprocess.CalledProcessError:
            continue
    return None


SEED_SPREAD_REF = 0.005  # nats; resume jumps > 3x this flag the run (DATA_FLEET 1.7)


def resume_jumps(losses, resumes):
    ks = sorted(int(k) for k in losses)
    out = []
    for r in resumes:
        after = [k for k in ks if k > r]
        before = [k for k in ks if k <= r]
        if len(after) < 1 or len(before) < 3:
            continue
        a, b, c, d = before[-3], before[-2], before[-1], after[0]
        ext = lambda x0, x1, x: losses[str(x1)] + (losses[str(x1)] - losses[str(x0)]) * (x - x1) / (x1 - x0)
        out.append(round(abs(losses[str(d)] - ext(b, c, d)) - abs(losses[str(c)] - ext(a, b, c)), 5))
    return out


def check(conf, losses, meta):
    """DATA_FLEET checks (as assemble.py) + n_params present."""
    errs = []
    rj = resume_jumps(losses, meta.get("resumes", []))
    meta["resume_jump_nats"] = rj
    if any(j > 3 * SEED_SPREAD_REF for j in rj):
        errs.append(f"resume discontinuity {max(rj):.3f} nats")
    T = conf["schedule"]["total_steps"]
    if any(not math.isfinite(v) for v in losses.values()):
        errs.append("non-finite loss")
    if "0" not in losses:
        errs.append("no step 0")
    if str(T) not in losses and not meta.get("diverged"):
        errs.append("no final step")
    ev = conf["eval_interval"]
    want = set(range(0, T + 1, ev)) | {T}
    have = set(int(k) for k in losses)
    if not meta.get("diverged") and want != have:
        errs.append(f"eval grid mismatch ({len(have)} vs {len(want)})")
    if len(have) < 20:
        errs.append(f"only {len(have)} evals")
    if meta.get("diverged"):
        errs.append("diverged")
    if not conf.get("n_params"):
        errs.append("no n_params")
    return errs


def write_run(b, src_tag):
    """Route one returned run. Returns (split, rid, errs) or None if it was a duplicate."""
    conf, losses, ev, meta = b["config"], b["losses"], b["evals"], b["meta"]
    rid = conf["run_id"]
    split = meta["split"]
    assert split in ("public", "hidden"), split
    files, h = code_at(meta["code_commit"])
    if h != meta["code_sha256_16"]:
        real = commit_for_hash(meta["code_sha256_16"])
        if real is None:
            return split, rid, ["code hash matches no commit"]
        files, h = code_at(real)
        meta["code_commit_spec"] = meta["code_commit"]
        meta["code_commit"] = conf["code_commit"] = real
    errs = check(conf, losses, meta)
    root = PUB if split == "public" else PRIV
    dst = os.path.join(root, rid)
    if os.path.exists(os.path.join(dst, "losses.json")):
        old = json.load(open(os.path.join(dst, "meta.json")))
        if old.get("created") == meta.get("created"):
            return None  # the same copy, returned a second time (kept in the store)
        rep = os.path.join(root + "_replicates", f"{rid}__{src_tag}")  # same-seed re-run: keep aside
        os.makedirs(rep, exist_ok=True)
        for k, v in (("config", conf), ("losses", losses), ("evals", ev), ("meta", meta)):
            json.dump(v, open(os.path.join(rep, k + ".json"), "w"))
        return None
    ks = sorted(losses, key=int)[1:]
    runmin, unstable = float("inf"), False
    for k in ks:
        runmin = min(runmin, losses[k])
        unstable = unstable or losses[k] > runmin + 0.3
    meta["unstable"] = unstable
    meta["unstable_final_gap_nats"] = round(losses[ks[-1]] - min(losses[k] for k in ks), 6) if ks else 0.0
    meta["check_errors"] = errs
    meta["collected_from"] = src_tag
    os.makedirs(dst + ".tmp", exist_ok=True)
    json.dump(conf, open(os.path.join(dst + ".tmp", "config.json"), "w"), indent=2)
    json.dump(ev, open(os.path.join(dst + ".tmp", "evals.json"), "w"))
    json.dump(meta, open(os.path.join(dst + ".tmp", "meta.json"), "w"))
    for f in ["model.py", "optimizer.py"]:
        open(os.path.join(dst + ".tmp", f), "wb").write(files[f])
    json.dump(losses, open(os.path.join(dst + ".tmp", "losses.json"), "w"), indent=1)
    os.rename(dst + ".tmp", dst)
    return split, rid, errs


def collect_block(st, blk, pod):
    edir = os.path.join(pod["dir"], "execs", blk["eid"])
    res = json.load(open(os.path.join(edir, "result.json")))
    out = os.path.join(edir, "out")
    got, stat = set(), {}
    for p in sorted(glob.glob(os.path.join(out, "runs", "*.json.gz"))):
        try:
            b = json.load(gzip.open(p, "rt"))
        except Exception as e:  # truncated output
            log("bad bundle", p, e)
            continue
        r = write_run(b, f"{blk['pod']}-{blk['eid']}")
        rid = b["config"]["run_id"]
        got.add(rid)
        if r:
            split, rid, errs = r
            st["hist"].append(dict(t=now(), rid=rid, split=split, fam=b["config"]["family"], errs=len(errs),
                                   hw=blk["hw"], wall=b["meta"].get("wall_seconds"), k=b["meta"].get("runs_packed_per_gpu"),
                                   est=blk.get("est", {}).get(rid), cal=blk.get("cal", 1.0), diverged=b["meta"].get("diverged"),
                                   unstable=b["meta"].get("unstable")))
    qs = os.path.join(out, "queue_status.jsonl")
    if os.path.exists(qs):
        for l in open(qs):
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                continue
            stat[x["run_id"]] = x
    for rid in blk["rids"]:
        r = st["runs"].setdefault(rid, {})
        if rid in got:
            r.update(st="done")
            continue
        if r.get("st") == "done" or (r.get("pod"), r.get("eid")) != (blk["pod"], blk["eid"]):
            continue  # this block's copy was not the live assignment (e.g. a duplicate): leave the run alone
        s = stat.get(rid, {}).get("status")
        if s == "already_collected":
            r.update(st="done")
        elif s == "checkpointed":
            r.update(st="pending", hint=blk["pod"], ck_hw=blk["hw"])
        elif s in ("busy_elsewhere", "claimed_elsewhere"):  # another (released) block runs it now
            r.update(st="pending", hint=None, not_before=now() + 45 * 60)
        elif s == "failed":
            r["tries"] = r.get("tries", 0) + 1
            r.update(st="failed" if r["tries"] >= 3 else "pending", hint=None,
                     last=stat[rid].get("last", "")[:200])
        else:  # skipped / not reached / block lost
            r.update(st="pending", hint=None)
            if blk.get("started_seen") and s != "skipped" and s != "stale":
                r["ck_hw"] = blk["hw"]  # its checkpoint, if one was written, is in the store
    blk["done"] = True
    blk["rc"] = res.get("rc")
    blk["finished"] = res.get("finished_at")
    blk["started"] = res.get("started_at")
    blk["n_got"] = len(got)
    blk["used_min"] = round((res.get("seconds") or 0) / 60, 1)
    log(f"collected {blk['pod']} {blk['eid']} rc={res.get('rc')} runs={len(got)}/{len(blk['rids'])} "
        f"({(res.get('seconds') or 0)/60:.0f} min)")


# ---------------------------------------------------------------- block building
def build_block(st, specs, prio, pod, hidden, minutes, cap=1e9):
    """cap: minutes left before the pod is killed (pod timeout), after the work already queued there"""
    hw = pod["hw"]
    calib = st["calib"]
    minutes = min(minutes, cap)
    pend = [rid for rid, r in st["runs"].items() if r.get("st") == "pending"]
    want_hidden = lambda s: s["split_hint"] == "hidden"
    pend = [rid for rid in pend if st["runs"][rid].get("not_before", 0) < now()
            and st["runs"][rid].get("ck_hw", hw) == hw]  # a checkpoint is only continued on the same kind of card
    cand = [rid for rid in pend if rid in specs and want_hidden(specs[rid]) == hidden
            and run_minutes(specs[rid], hw, calib, 1) * 1.2 + 4 <= cap]
    if hw == "H100":
        cand = [rid for rid in cand if specs[rid]["family"] not in LEGACY
                and card_minutes(specs[rid], hw, calib) <= 150]
    if not cand:
        return None
    # pod affinity first (checkpoints live there), then priority
    cand.sort(key=lambda rid: (st["runs"][rid].get("hint") != pod["name"], "ck_hw" not in st["runs"][rid], prio[rid]))
    first = specs[cand[0]]
    cm0 = card_minutes(first, hw, calib)
    if cm0 > minutes * 0.6 or run_minutes(first, hw, calib, pack_k(first, hw)) > minutes * 1.3:
        cm0 = run_minutes(first, hw, calib, 1) - 1.5  # a long run alone on the card, full speed
        need = "legacy" if first["family"] in LEGACY else "pool"
        return dict(rids=[cand[0]], k=1, minutes=round(cm0 * 1.2 + 4, 1), est={cand[0]: round(cm0 + 1.5, 2)},
                    need=need, hidden=hidden, hw=hw, card_min=round(cm0, 1), cal=calib.get(hw, 1.0))
    k = pack_k(first, hw)
    chosen, tot, est = [], 0.0, {}
    for rid in cand:
        s = specs[rid]
        if pack_k(s, hw) < k:  # bigger model than the block's class: leave it for a block of its own class
            continue
        cm = card_minutes(s, hw, calib)
        if cm > minutes * 0.6:  # long runs get a block of their own
            continue
        e = run_minutes(s, hw, calib, k)
        if e > minutes * 1.3:  # overhead-bound and long: leave it for a solo block
            continue
        cm = e / k
        if chosen and tot + cm > minutes * 1.05:
            if tot > minutes * 0.8:
                break
            continue
        chosen.append(rid)
        est[rid] = round(e, 2)
        tot += cm
        if len(chosen) >= 120:
            break
    if not chosen:
        return None
    block_min = max(minutes, max(est.values()) * 1.1)
    need = "legacy" if all(specs[r]["family"] in LEGACY for r in chosen) else "pool"
    return dict(rids=chosen, k=k, minutes=round(block_min, 1), est=est, need=need, hidden=hidden, hw=hw,
                card_min=round(tot, 1), cal=calib.get(hw, 1.0))


LEGACY_COMMIT = {"gpu-steplaw": "a6c0b5a8beb48f46c78656823f1af07a9f15329f",
                 "B-SCHED-gpu": "e75920f5ab1d6e30d938877710f4cc08e1f81a34", "B-OPT-gpu": "adfefb37c91a8411a6711e692bba45297335aaed"}


def launch(st, specs, pod, blk):
    def fix(s):  # first-generation families record the commit whose code run_queue uses for them
        c = LEGACY_COMMIT.get(s["family"])
        return dict(s, code_commit=c) if c else s
    payload = {"specs": [fix(specs[r]) for r in blk["rids"]], "est": blk["est"]}
    raw = gzip.compress(json.dumps(payload).encode(), 9)
    b64 = base64.b64encode(raw).decode()
    st["seq"] += 1
    tag = f"b{st['seq']:05d}"
    store = E.get("LOSSCAST_STORE_ROOT", "")
    pre = f"export LC_STORE={store}; " if store else ""
    cmd = (pre + f"(python3 engine/kill_runs.py --watch 3600 >/dev/null 2>&1 &); "
           f"echo {b64} | base64 -d > /root/{tag}.json.gz && python3 engine/pod_init.py {blk['need']} && "
           f"cd engine && /root/venv/bin/python run_queue.py /root/{tag}.json.gz --k {blk['k']} "
           f"--minutes {blk['minutes']}" + (f" --stale_after {blk['stale_after']:.0f}" if blk.get("stale_after") else "") +
           f"; rc=$?; cp /root/cache/tok/manifest.json $MK_EXEC_OUT/ 2>/dev/null; exit $rc")
    if len(cmd) > 120_000:
        raise RuntimeError(f"command too long ({len(cmd)})")
    timeout = int((95 + blk["minutes"] * 1.5 + 15) * 60)
    rc, out = mk(pod, "exec", "--detach", "--timeout", str(timeout), "--", cmd)
    eid = None
    for w in out.split():
        w = w.strip(";`,.")
        if w.startswith("e") and w[1:].isdigit():
            eid = w
            break
    if rc != 0 or eid is None:
        log("launch failed", pod["name"], rc, out[-300:])
        if "no answer from the run's bridge" in out:
            st.setdefault("mk_down_until", {})[pod["name"]] = now() + 20 * 60
        return None
    blk.update(eid=eid, pod=pod["name"], tag=tag, launched=now(), done=False)
    st["blocks"].append(blk)
    for r in blk["rids"]:
        st["runs"][r].update(st="assigned", pod=pod["name"], eid=eid)
    log(f"launched {pod['name']} {eid} {tag} {'HIDDEN' if blk['hidden'] else 'public'} k={blk['k']} "
        f"{len(blk['rids'])} runs {blk['minutes']:.0f} min ({blk['card_min']:.0f} card-min)")
    return eid


def hidden_share(st):
    """Hidden share of GB200 card time: collected runs (wall / packing, same-seed duplicates excluded) plus the
    planned card time of hidden blocks in flight."""
    done = {"hidden": 0.0, "public": 0.0}
    for h in st["hist"]:
        if h["hw"] == "GB200" and h.get("wall"):
            done[h["split"]] += h["wall"] / 60 / (h.get("k") or 1)
    fly = sum(b["card_min"] for b in st["blocks"] if b["hw"] == "GB200" and b["hidden"] and not b.get("done")
              and not b.get("released"))
    return (done["hidden"] + fly) / max(1.0, done["hidden"] + done["public"] + fly)


def adopt(st, specs, P):
    """Register blocks found in pod exec requests but missing from the state (e.g. after a crash)."""
    known = {(b["pod"], b["eid"]) for b in st["blocks"]}
    for name, pod in P.items():
        for rq in glob.glob(os.path.join(pod["dir"], "execs", "e*", "request.json")):
            eid = os.path.basename(os.path.dirname(rq))
            if (name, eid) in known:
                continue
            try:
                r = json.load(open(rq))
            except (json.JSONDecodeError, FileNotFoundError):
                continue
            cmd = " ".join(r.get("cmd") or [])
            if "run_queue.py /root/b" not in cmd:
                continue
            b64 = cmd.split("echo ", 1)[1].split(" ", 1)[0]
            payload = json.loads(gzip.decompress(base64.b64decode(b64)))
            tag = cmd.split("/root/", 1)[1].split(".json.gz", 1)[0]
            k = int(cmd.split("--k ", 1)[1].split()[0])
            minutes = float(cmd.split("--minutes ", 1)[1].split(";")[0].split()[0])
            rids = [x["run_id"] for x in payload["specs"]]
            hw = pod["hw"]
            blk = dict(rids=rids, k=k, minutes=minutes, est=payload["est"], hidden=any(x["split_hint"] == "hidden" for x in payload["specs"]),
                       hw=hw, card_min=round(sum((payload["est"][x] - 1.5) / k for x in rids), 1), cal=st["calib"].get(hw, 1.0),
                       eid=eid, pod=name, tag=tag, launched=r.get("submitted_ts") or now(), done=False,
                       need="legacy" if "pod_init.py legacy" in cmd else "pool")
            st["blocks"].append(blk)
            st["seq"] = max(st["seq"], int(tag[1:]))
            for x in rids:
                if st["runs"].get(x, {}).get("st") != "done":
                    st["runs"].setdefault(x, {}).update(st="assigned", pod=name, eid=eid)
            log(f"adopted {name} {eid} {tag} {len(rids)} runs")


# ---------------------------------------------------------------- calibration
def recalibrate(st, specs):
    for hw in ("GB200", "H100"):
        xs = []
        for h in st["hist"][-400:]:
            if h["hw"] != hw or not h.get("wall") or not h.get("est") or h["rid"] not in specs or h.get("diverged"):
                continue
            # observed per-run minutes vs the estimate used at launch (made with calibration h["cal"])
            obs, est = h["wall"] / 60 - 1.5, h["est"] - 1.5
            if est > 2:
                xs.append(obs / est * h.get("cal", 1.0))
        if len(xs) >= 8:
            xs.sort()
            new = round(min(4.0, max(0.25, xs[len(xs) // 2])), 3)
            if abs(new / st["calib"].get(hw, 1.0) - 1) > 0.05:
                st["calib"][hw] = new
                st.setdefault("calib_log", []).append([now(), hw, len(xs), new])


# ---------------------------------------------------------------- cycle
def cycle(dry=False):
    os.makedirs(STATE, exist_ok=True)
    st = load_state()
    specs, prio = load_specs()
    done = collected_ids()
    for rid in specs:
        r = st["runs"].setdefault(rid, {"st": "pending"})
        if rid in done:
            r["st"] = "done"
    P = pods()
    for name, p in P.items():
        p["name"] = name
    adopt(st, specs, P)
    for blk in st["blocks"]:
        pod = P.get(blk["pod"])
        if pod and pod["tasks"].get("exec-" + blk["eid"]) == "running":
            blk["started_seen"] = True
    # 1. collect finished blocks
    for blk in st["blocks"]:
        if blk.get("done"):
            continue
        pod = P.get(blk["pod"])
        if pod and os.path.exists(os.path.join(pod["dir"], "execs", blk["eid"], "result.json")):
            collect_block(st, blk, pod)
        elif pod and not blk.get("released") and (
                (blk.get("stale_after") and now() > blk["stale_after"] + 60 and not blk.get("started_seen"))
                or (not pod["warm"] and now() - max(blk["launched"], pod["beat"]) > 40 * 60)
                or (pod["state"] == "stopped" and not blk.get("started_seen"))):
            # queued on a pod that did not come up in time: its run_queue will refuse to start (stale_after),
            # so its specs can go elsewhere; a pod that stays down for 2.5 h loses its blocks too
            blk["released"] = True
            for r in blk["rids"]:
                if st["runs"][r].get("st") == "assigned":
                    st["runs"][r].update(st="pending")
                    if blk.get("started_seen"):
                        st["runs"][r]["ck_hw"] = blk["hw"]
            log(f"released {blk['pod']} {blk['eid']} (pod not warm)")
    recalibrate(st, specs)
    # 2. top up
    t_run = (now() - st.setdefault("t0", now())) / 3600
    minutes = 45 if t_run < 1.5 else 70
    for name, p in P.items():
        if p["state"] == "stopped" or st.setdefault("mk_down_until", {}).get(name, 0) > now():
            continue  # bridge gave up / not answering: sending would block 90 s and nothing would run
        out_blocks = [b for b in st["blocks"] if b["pod"] == name and not b.get("done") and not b.get("released")]
        # pod lifetime: the pod job is killed pod.timeout_s after it became warm; plan blocks to end before that
        ws = st.setdefault("warm_since", {}).setdefault(name, {})
        if p["warm"] and str(p["epoch"]) not in ws:
            ws[str(p["epoch"])] = now()
        life = p.get("timeout_s", 21600)
        t_w = ws.get(str(p["epoch"]))
        def cap_now():
            end = float(E.get("LOSSCAST_END_TS", "0") or 0)  # operator's end: results must be back before it
            c_end = (end - now()) / 60 - 12 - sum(b["minutes"] for b in out_blocks if not b.get("started_seen")) / max(1, p["ncards"]) if end else 1e9
            if not (p["warm"] and t_w):
                return c_end
            return c_end  # a pod may end in mid-block: checkpoints are in the store and the block resumes
        cards = p["ncards"] if p["warm"] else 0
        target = cards + max(1, cards // 2) if p["warm"] else 0  # a pod gets its first block within a cycle of becoming warm
        while len(out_blocks) < target:
            hid_share = hidden_share(st)
            hidden = p["hw"] == "GB200" and hid_share < HIDDEN_FRAC
            cap = cap_now()
            if cap < 25:
                break
            blk = build_block(st, specs, prio, p, hidden, minutes, cap)
            if blk is None and hidden:
                blk = build_block(st, specs, prio, p, False, minutes, cap)
            if blk is None:
                break
            if dry:
                log("DRY", name, blk["k"], len(blk["rids"]), blk["minutes"], blk["hidden"], blk["rids"][:2])
                for r in blk["rids"]:
                    st["runs"][r]["st"] = "assigned"
                out_blocks.append(blk)
                continue
            if not p["warm"]:
                blk["stale_after"] = now() + 50 * 60
            if launch(st, specs, p, blk) is None:
                break
            out_blocks.append(blk)
    if not dry:
        save_state(st)
    return st, P


def loop(period=180):
    while True:
        try:
            cycle()
        except Exception as e:  # keep the fleet going; the error is in the log
            import traceback
            traceback.print_exc()
        time.sleep(period)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cycle"
    if cmd == "cycle":
        cycle()
    elif cmd == "dry":
        cycle(dry=True)
    elif cmd == "loop":  # prefer run_loop.sh (re-executes this file each cycle, so edits take effect)
        loop(int(sys.argv[2]) if len(sys.argv) > 2 else 180)
