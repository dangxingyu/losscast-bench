"""Login-machine side: collect returned run dirs from ../execs/*/out/runs, add the code files of the
recorded code_commit, run the DATA_FLEET checks, and route each run by its split:
  public -> $LOSSCAST_PUBLIC_DIR/<run_id>/
  hidden -> $LOSSCAST_PRIVATE_DIR/runs/<run_id>/   (never anywhere else)
Writes a summary of PUBLIC runs to $LOSSCAST_WORKSPACE/notes/results/runs_public.csv and of hidden runs to
$LOSSCAST_PRIVATE_DIR/runs_hidden.csv. Returned job outputs are read from $LOSSCAST_EXECS/*/out/runs/*.
"""
import csv
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess

def _env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"set {name} (see fleet/gpu/README.md, 'Paths')")
    return v


WS = _env("LOSSCAST_WORKSPACE")
EXECS = _env("LOSSCAST_EXECS")
REPO = os.environ.get("LOSSCAST_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PUB = _env("LOSSCAST_PUBLIC_DIR")
PRIV = os.path.join(_env("LOSSCAST_PRIVATE_DIR"), "runs")
_code = {}
PUB_REP = os.path.join(WS, "notes/results/replicates")
PRIV_REP = os.path.join(_env("LOSSCAST_PRIVATE_DIR"), "replicates")
first_exec = {}


def code_at(commit):
    if commit not in _code:
        files = {}
        for f in ["model.py", "optimizer.py", "train.py"]:
            files[f] = subprocess.check_output(["git", "-C", REPO, "show", f"{commit}:fleet/gpu/{f}"])
        h = hashlib.sha256(b"".join(files[f] for f in ["model.py", "optimizer.py", "train.py"])).hexdigest()[:16]
        _code[commit] = (files, h)
    return _code[commit]


def commit_for_hash(h):
    revs = subprocess.check_output(["git", "-C", REPO, "log", "--format=%H", "--", "fleet/gpu"]).decode().split()
    for r in revs:
        try:
            if code_at(r)[1] == h:
                return r
        except subprocess.CalledProcessError:
            continue
    return None


SEED_SPREAD_REF = 0.005  # measured public seed spread at the final eval (nats); flag jumps > 3x this


def resume_jumps(losses, resumes):
    """For each resume step r: |l(first eval after r) - linear extrapolation of the two evals before r|,
    minus the same quantity at the preceding eval (so ordinary curvature is not counted)."""
    ks = sorted(int(k) for k in losses)
    out = []
    for r in resumes:
        after = [k for k in ks if k > r]
        before = [k for k in ks if k <= r]
        if len(after) < 1 or len(before) < 3:
            continue
        a, b, c, d = before[-3], before[-2], before[-1], after[0]
        ext = lambda x0, x1, x: losses[str(x1)] + (losses[str(x1)] - losses[str(x0)]) * (x - x1) / (x1 - x0)
        jump = abs(losses[str(d)] - ext(b, c, d)) - abs(losses[str(c)] - ext(a, b, c))
        out.append(round(jump, 5))
    return out


def check(conf, losses, meta):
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
    return errs


def main():
    rows = {"public": [], "hidden": []}
    for d in sorted(glob.glob(os.path.join(EXECS, "*/out/runs/*"))):
        rid = os.path.basename(d)
        if not os.path.exists(os.path.join(d, "losses.json")) or not rid.startswith("lcv1_"):
            continue
        conf = json.load(open(os.path.join(d, "config.json")))
        losses = json.load(open(os.path.join(d, "losses.json")))
        meta = json.load(open(os.path.join(d, "meta.json")))
        split = meta["split"]
        assert split in ("public", "hidden"), split
        files, h = code_at(meta["code_commit"])
        errs = check(conf, losses, meta)
        if h != meta["code_sha256_16"]:
            # the job snapshot carried a later commit of the training code: find the commit whose
            # model/optimizer/train files hash to what actually ran and record that one
            real = commit_for_hash(meta["code_sha256_16"])
            if real is None:
                errs.append("code hash matches no commit")
            else:
                files, h = code_at(real)
                meta["code_commit_spec"] = meta["code_commit"]
                meta["code_commit"] = conf["code_commit"] = real
                json.dump(conf, open(os.path.join(d, "config.json"), "w"), indent=2)
                json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        dst = os.path.join(PUB if split == "public" else PRIV, rid)
        src_tag = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d))))  # exec id
        seen = first_exec.setdefault(rid, src_tag)
        if seen != src_tag and open(os.path.join(dst, "losses.json")).read() == open(os.path.join(d, "losses.json")).read():
            continue  # the same result copied out again by a later block
        if seen != src_tag:
            # same run id finished again (re-run after a pod loss): a same-seed replicate. Keep the first
            # result as the run; store the replicate next to it (private or public side accordingly).
            rep = os.path.join(PRIV_REP if split == "hidden" else PUB_REP, f"{rid}__{src_tag}")
            os.makedirs(rep, exist_ok=True)
            for f in ["config.json", "losses.json", "evals.json", "meta.json"]:
                shutil.copy(os.path.join(d, f), rep)
            continue
        os.makedirs(dst, exist_ok=True)
        # instability flag (EVAL_SPEC 2.3): eval loss ever > running minimum + 0.3 nats
        ks = sorted(losses, key=int)[1:]
        runmin, unstable = float("inf"), False
        for k in ks:
            runmin = min(runmin, losses[k])
            unstable = unstable or losses[k] > runmin + 0.3
        meta["unstable"] = unstable
        meta["unstable_final_gap_nats"] = round(losses[ks[-1]] - min(losses[k] for k in ks), 6) if ks else 0.0
        for f in ["config.json", "losses.json", "evals.json"]:
            shutil.copy(os.path.join(d, f), dst)
        json.dump(meta, open(os.path.join(dst, "meta.json"), "w"))
        for f in ["model.py", "optimizer.py"]:
            open(os.path.join(dst, f), "wb").write(files[f])
        ev = json.load(open(os.path.join(d, "evals.json")))
        T = str(conf["schedule"]["total_steps"])
        last = max(losses, key=int)
        rows[split].append({
            "run_id": rid, "family": conf["family"], "config_id": conf["config_id"], "seed": conf["seed"],
            "n_params": conf["n_params"], "lr": conf["optimizer"]["lr"], "batch_tokens": conf["data"]["batch_tokens"],
            "tokens": conf["data"]["tokens_total"], "sched": conf["schedule"]["lr_schedule"],
            "final_step": last, "final_primary": losses[last], "final_c4_en": ev["c4_en"].get(last),
            "wall_min": round(meta["wall_seconds"] / 60, 1), "packed": meta["runs_packed_per_gpu"],
            "resumes": len(meta["resumes"]), "max_resume_jump": max(meta["resume_jump_nats"], default=0.0),
            "diverged": meta["diverged"], "unstable": meta["unstable"],
            "unstable_final_gap": meta["unstable_final_gap_nats"], "errors": ";".join(errs)})
    for split, path in (("public", os.path.join(WS, "notes/results/runs_public.csv")),
                        ("hidden", os.path.join(_env("LOSSCAST_PRIVATE_DIR"), "runs_hidden.csv"))):
        if not rows[split]:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[split][0]))
            w.writeheader()
            w.writerows(sorted(rows[split], key=lambda r: r["run_id"]))
        bad = [r["run_id"] for r in rows[split] if r["errors"]]
        print(split, len(rows[split]), "runs;", len(bad), "with check errors", bad[:5])


if __name__ == "__main__":
    main()
