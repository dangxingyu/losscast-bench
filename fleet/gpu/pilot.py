"""T2 pilot runner for GPU-fleet families (LLM_TRACK section 4): validate, meter, queue, fetch.

    python pilot.py submit pilot.json --session S --budget_flops F   -> prints pilot id
    python pilot.py status --session S
    python pilot.py get ID --session S                               -> losses.json (+ evals.json) path

pilot.json (agent-written; only these fields are read, everything else is fixed by the family pipeline):
    {"family": "gpu-steplaw",
     "model": {"n_layers": 6, "d_model": 576, "n_heads": 9, "d_ff": 5016},
     "optimizer": {"lr": 2e-3, "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95},
     "data": {"batch_tokens": 65536, "tokens_total": 268435456},
     "schedule": {"lr_schedule": "cosine", "warmup_steps": 200}}
Rules enforced here (refuse = exit code 2 with a reason, nothing is launched):
  * family must be a GPU-fleet family with a pilot template (FAMILIES below); pipeline fields (code, data,
    tokenizer, eval sets, seq_len, activation/norm/positions, optimizer name) come from the template;
  * n_params(pilot) <= target_n_params / 4 (target size passed by the harness, never the target config);
  * FLOPs = 6 * n_params * tokens_total <= remaining session budget (ledger file per session);
  * seeds: pilots use seed 1000 + k (disjoint from test seeds 0, 1);
  * tokens_total and batch_tokens must be multiples of the family eval grid / seq_len.
Execution: the validated spec is appended to the session spool and run by run_queue.py on the fleet
(on this deployment: `mk exec -- ... run_queue.py spool.jsonl`); accelerator-seconds are read back from
meta.json and added to the ledger. This file is the interface + metering; the launcher is deployment-specific.
"""
import argparse
import json
import os
import sys

from fleet import SHAPES, STEPLAW_ARCH, VOCAB, make_spec

SPOOL = os.environ.get("LC_PILOT_SPOOL", "/tmp/lc_pilot")
FAMILIES = {
    "gpu-steplaw": dict(arch=STEPLAW_ARCH, seq_len=1024, eval_every_tokens=2 ** 23, opt="adamw",
                        final_lr_min=1e-5, grad_clip=1.0, eps=1e-8),
}


def n_params(m, seq_len, arch):
    L, d, ff = m["n_layers"], m["d_model"], m["d_ff"]
    gated = arch.get("activation", "swiglu") == "swiglu"
    per = 4 * d * d + (3 if gated else 2) * d * ff + (4 if arch.get("norm_type") == "layernorm" else 2) * d
    emb = VOCAB * d * (1 if arch.get("tied_embeddings") else 2)
    pos = 0 if arch.get("rope", True) else seq_len * d
    return L * per + emb + pos + 2 * d


def ledger(session):
    p = os.path.join(SPOOL, session, "ledger.json")
    return p, (json.load(open(p)) if os.path.exists(p) else {"budget_flops": None, "spent_flops": 0, "pilots": []})


def submit(a):
    pc = json.load(open(a.pilot))
    fam = FAMILIES.get(pc.get("family"))
    if fam is None:
        return refuse(f"family {pc.get('family')!r} has no pilot runner")
    m, o, d, s = pc["model"], pc.get("optimizer", {}), pc["data"], pc.get("schedule", {})
    N = n_params(m, fam["seq_len"], fam["arch"])
    if N > a.target_n_params / 4:
        return refuse(f"pilot has {N/1e6:.1f}M params > target/4 = {a.target_n_params/4e6:.1f}M")
    bt, tok = int(d["batch_tokens"]), int(d["tokens_total"])
    if bt % fam["seq_len"] or fam["eval_every_tokens"] % bt or tok % fam["eval_every_tokens"]:
        return refuse("batch_tokens must divide eval_every_tokens and tokens_total must be a multiple of it")
    flops = 6 * N * tok
    lp, led = ledger(a.session)
    if led["budget_flops"] is None:
        led["budget_flops"] = a.budget_flops
    if led["spent_flops"] + flops > led["budget_flops"]:
        return refuse(f"budget: {flops:.3g} FLOPs requested, {led['budget_flops'] - led['spent_flops']:.3g} left")
    k = len(led["pilots"])
    shape = f"pilot_{m['n_layers']}x{m['d_model']}"
    SHAPES[shape] = (m["n_layers"], m["d_model"], m["n_heads"], m["d_ff"])
    lr = float(o.get("lr", 1e-3))
    spec = make_spec(pc["family"], shape, opt=fam["opt"], lr=lr, wd=float(o.get("weight_decay", 0.1)),
                     beta1=float(o.get("beta1", 0.9)), beta2=float(o.get("beta2", 0.95)), eps=fam["eps"],
                     grad_clip=fam["grad_clip"], batch_tokens=bt, seq_len=fam["seq_len"], tokens=tok,
                     sched=s.get("lr_schedule", "cosine"), warmup_steps=int(s.get("warmup_steps", 0)),
                     final_lr_ratio=fam["final_lr_min"] / lr, seed=1000 + k, arch=fam["arch"],
                     split="pilot", eval_every_tokens=fam["eval_every_tokens"], short=f"pilot{k}")
    pid = f"{a.session}-p{k}"
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    with open(os.path.join(SPOOL, a.session, "spool.jsonl"), "a") as f:
        f.write(json.dumps(spec) + "\n")
    led["spent_flops"] += flops
    led["pilots"].append({"id": pid, "run_id": spec["run_id"], "n_params": N, "tokens": tok, "flops": flops,
                          "accelerator_seconds": None})
    json.dump(led, open(lp, "w"), indent=1)
    print(pid)
    return 0


def refuse(msg):
    print("REFUSED:", msg, file=sys.stderr)
    return 2


def status(a):
    _, led = ledger(a.session)
    print(json.dumps(led, indent=1))
    return 0


def get(a):
    _, led = ledger(a.session)
    p = next((x for x in led["pilots"] if x["id"] == a.id), None)
    if p is None:
        return refuse("unknown pilot id")
    d = os.path.join(SPOOL, a.session, "results", p["run_id"])
    if not os.path.exists(os.path.join(d, "losses.json")):
        print("pending")
        return 1
    print(d)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("submit")
    x.add_argument("pilot")
    x.add_argument("--session", required=True)
    x.add_argument("--budget_flops", type=float, required=True)
    x.add_argument("--target_n_params", type=float, required=True)
    x = sub.add_parser("status")
    x.add_argument("--session", required=True)
    x = sub.add_parser("get")
    x.add_argument("id")
    x.add_argument("--session", required=True)
    a = ap.parse_args()
    sys.exit({"submit": submit, "status": status, "get": get}[a.cmd](a))
