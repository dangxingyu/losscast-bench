"""Train one LossCast run from a run spec and write the standard run directory.

Usage: python train.py SPEC.json [--out DIR] [--ckpt_dir /root/ckpt] [--max_minutes M]

SPEC is a benchmark config.json (run_id, model, optimizer, data, schedule, eval_interval,
seed). The trainer:
  * builds model.py::Model and optimizer.py::build_optimizer exactly as recorded;
  * reads training sequences from the fixed DCLM token stream: the stream is cut into
    non-overlapping windows of seq_len+1 tokens, permuted with numpy seed `seed`;
    step s uses windows [s*B, (s+1)*B) of that permutation (B = batch_tokens/seq_len);
  * evaluates at step 0, every eval_interval steps and at total_steps on two fixed held-out
    sets: DCLM held-out (primary, `losses.json`) and C4-en validation, each the first
    data.eval_tokens (2^21) tokens cut into seq_len windows; mean token cross-entropy in nats
    (bf16 autocast, fp32 CE);
  * checkpoints model/optimizer/log every ~ckpt_minutes to ckpt_dir and resumes from it,
    so a killed job re-run continues the same run bit-for-bit in data order;
  * writes OUT/RUN_ID/{config.json, losses.json, evals.json, meta.json} (DATA_FLEET section 2;
    model.py / optimizer.py are the files of the recorded code_commit).
Seeds: torch.manual_seed(seed) for init; data order permutation seed = seed.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model, count_params  # noqa: E402
from optimizer import build_optimizer, eval_params, lr_multiplier, train_params  # noqa: E402

TOK = "/root/cache/tok"


def code_version():
    h = hashlib.sha256()
    for f in ["model.py", "optimizer.py", "train.py"]:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


class Stream:
    def __init__(self, seq_len, seed, train_pool_tokens=None):
        if train_pool_tokens:  # fixed pool: the first train_pool_tokens tokens of the stream (prep_data.py)
            man = json.load(open(os.path.join(TOK, "manifest_pool.json")))
            assert man["tokens"] >= int(train_pool_tokens), ("token pool too small", man["tokens"], train_pool_tokens)
            n = int(train_pool_tokens)
        else:  # first-generation families: the 27-file pool recorded in manifest.json
            man = json.load(open(os.path.join(TOK, "manifest.json")))
            n = man["dclm_train"]["tokens"]
        self.data = np.memmap(os.path.join(TOK, "dclm_train.u16"), dtype=np.uint16, mode="r", shape=(n,))
        self.L = seq_len + 1
        self.nwin = n // self.L
        self.perm = np.random.default_rng(seed).permutation(self.nwin)

    def batch(self, step, B):
        idx = np.arange(step * B, (step + 1) * B) % self.nwin  # wraps (=2nd epoch) only if run > pool
        w = self.perm[idx]
        x = np.stack([self.data[i * self.L:(i + 1) * self.L] for i in np.sort(w)]).astype(np.int64)
        return torch.from_numpy(x)


def load_eval(name, seq_len, mb, ntok):
    a = np.fromfile(os.path.join(TOK, name + ".u16"), dtype=np.uint16).astype(np.int64)[: ntok + 1]
    n = (len(a) - 1) // seq_len // mb * mb  # whole eval micro-batches only (fixed shapes)
    x = torch.from_numpy(a[: n * seq_len + 1])
    return x[:-1].view(n, seq_len), x[1:].view(n, seq_len)


@torch.no_grad()
def evaluate(loss_sum_fn, ev, mb):
    X, Y = ev
    tot, cnt = 0.0, 0
    for i in range(0, X.shape[0], mb):
        x, y = X[i:i + mb].cuda(non_blocking=True), Y[i:i + mb].cuda(non_blocking=True)
        tot += loss_sum_fn(x, y).item()
        cnt += y.numel()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--out", default="/root/results")
    ap.add_argument("--ckpt_dir", default="/root/ckpt")
    ap.add_argument("--ckpt_minutes", type=float, default=10.0)
    ap.add_argument("--max_minutes", type=float, default=1e9, help="stop (with checkpoint) after this long")
    ap.add_argument("--no_compile", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    cfg = json.load(open(args.spec))
    rid = cfg["run_id"]
    out_dir = os.path.join(args.out, rid)
    if os.path.exists(os.path.join(out_dir, "losses.json")):
        print(f"[{rid}] already done", flush=True)
        return 0
    mcfg, ocfg, dcfg, scfg = cfg["model"], cfg["optimizer"], cfg["data"], cfg["schedule"]
    seed = int(cfg["seed"])
    T = int(scfg["total_steps"])
    S = int(dcfg["seq_len"])
    B = int(dcfg["batch_tokens"]) // S
    mb = int(cfg.get("micro_batch", B))
    assert B % mb == 0
    accum = B // mb
    ev_int = int(cfg["eval_interval"])

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = Model(dict(mcfg, max_seq_len=S)).cuda()
    n_params, n_nonemb = count_params(model), count_params(model, True)
    opt = build_optimizer(model, ocfg)
    clip = ocfg.get("grad_clip")

    def loss_fn(x, y, reduction="mean"):
        # loss inside the compiled graph: inductor fuses the fp32 upcast into the CE kernel,
        # so no full fp32 copy of the logits is materialised
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.reshape(-1), reduction=reduction)

    train_loss_fn = loss_fn if args.no_compile else torch.compile(loss_fn)

    def _eval_loss(x, y):
        model.eval()
        r = loss_fn(x, y, reduction="sum")
        model.train()
        return r

    eval_loss_fn = _eval_loss if args.no_compile else torch.compile(lambda x, y: loss_fn(x, y, reduction="sum"))

    stream = Stream(S, seed, dcfg.get("train_pool_tokens"))
    ev_mb = max(1, min(32, 2 ** 16 // S))
    ev_tok = int(dcfg.get("eval_tokens", 2 ** 21))
    evals = {"dclm_heldout": load_eval("dclm_heldout", S, ev_mb, ev_tok),
             "c4_en": load_eval("c4en_val", S, ev_mb, ev_tok)}
    primary = dcfg["eval_dataset"]

    ck = os.path.join(args.ckpt_dir, rid + ".pt")
    log = {"evals": {}, "train_loss": {}, "grad_norm": {}, "lr_mult": {}, "train_ema": {}, "ema": None,
           "gpu_seconds": 0.0}
    step = 0
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["cpu_rng"].cpu())
        torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        log, step = st["log"], st["step"]
        log.setdefault("resumes", []).append(step)
        print(f"[{rid}] resumed at step {step}", flush=True)

    seg_start_box = [time.time()]

    def save_ckpt():
        log["gpu_seconds"] += time.time() - seg_start_box[0]
        seg_start_box[0] = time.time()
        os.makedirs(args.ckpt_dir, exist_ok=True)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(), log=log, step=step), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    def do_eval(s):
        if str(s) in log["evals"]:
            return
        eval_params(opt)  # Schedule-Free: evaluate the averaged iterate x
        r = {k: evaluate(eval_loss_fn, v, ev_mb) for k, v in evals.items()}
        train_params(opt)
        log["evals"][str(s)] = r
        if log["ema"] is not None:
            log["train_ema"][str(s)] = log["ema"]
        print(f"[{rid}] step {s} eval " + " ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)

    t_ck = time.time()
    t_train = 0.0
    tok_per_step = B * S
    diverged = False
    nxt = stream.batch(step, B) if step < T else None
    while step < T:
        if step % ev_int == 0:
            do_eval(step)
        t0 = time.time()
        mult = lr_multiplier(step, scfg)
        opt.set_lr_multiplier(mult)
        xb = nxt.cuda(non_blocking=True)
        loss_acc = 0.0
        for k in range(accum):
            chunk = xb[k * mb:(k + 1) * mb]
            loss = train_loss_fn(chunk[:, :-1], chunk[:, 1:])
            (loss / accum).backward()
            loss_acc += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
        opt.step(step_idx=step)
        opt.zero_grad(set_to_none=True)
        if step + 1 < T:
            nxt = stream.batch(step + 1, B)  # CPU gather overlaps with queued GPU work
        lval = (loss_acc / accum).item()
        log["ema"] = lval if log["ema"] is None else 0.95 * log["ema"] + 0.05 * lval
        t_train += time.time() - t0
        step += 1
        if step <= 10 or (step <= 1000 and step % 10 == 0) or step % 100 == 0:
            log["train_loss"][str(step)] = lval
            log["grad_norm"][str(step)] = float(gn)
            log["lr_mult"][str(step)] = mult
        if step % 100 == 0:
            print(f"[{rid}] step {step}/{T} loss {lval:.4f} gn {float(gn):.3f} "
                  f"{tok_per_step * 100 / max(1e-9, t_train) / 1e6:.2f}Mtok/s", flush=True)
            t_train = 0.0
        if not math.isfinite(lval) or (step > 200 and lval > 12.0):
            diverged = True
            print(f"[{rid}] DIVERGED at step {step} loss {lval}", flush=True)
            break
        if time.time() - t_ck > args.ckpt_minutes * 60 and step < T:
            save_ckpt()
            t_ck = time.time()
        if (time.time() - t_start) / 60 > args.max_minutes and step < T:
            save_ckpt()
            print(f"[{rid}] time budget hit at step {step}; checkpointed", flush=True)
            return 3
    if not diverged:
        do_eval(T)

    # ---- write the DATA_FLEET run directory ----------------------------------------------
    log["gpu_seconds"] += time.time() - seg_start_box[0]
    os.makedirs(out_dir, exist_ok=True)
    meta_keys = ("micro_batch", "split_hint", "pack", "est_min")
    conf = {k: v for k, v in cfg.items() if k not in meta_keys}
    conf["n_params"] = n_params
    conf["n_params_nonembed"] = n_nonemb
    conf["hardware"] = torch.cuda.get_device_name(0)
    conf["precision"] = "bf16"
    conf["dp_size"] = 1
    conf["tp_size"] = 1
    steps_sorted = sorted(log["evals"], key=int)
    losses = {s: round(log["evals"][s][primary], 6) for s in steps_sorted}
    evals_out = {"tokens": {s: int(s) * B * S for s in steps_sorted}}
    for k in evals:
        evals_out[k] = {s: round(log["evals"][s][k], 6) for s in steps_sorted}
    evals_out["train_loss_smoothed"] = {s: round(v, 6) for s, v in log["train_ema"].items()}
    evals_out["train_loss_smoothed_note"] = "EMA(0.95 per step) of the training minibatch loss, read at eval steps"
    pack = int(cfg.get("pack", 1))
    meta = {"family": cfg.get("family"), "config_id": cfg.get("config_id"), "seed": seed,
            "split": cfg.get("split_hint"), "code_repo": cfg.get("code_repo"), "code_commit": cfg.get("code_commit"),
            "code_kind": "ran", "code_sha256_16": code_version(),
            "hardware": f"1x {torch.cuda.get_device_name(0)} (CoreWeave)",
            "runs_packed_per_gpu": pack, "wall_seconds": round(log["gpu_seconds"], 1),
            "accelerator_hours_share": round(log["gpu_seconds"] / 3600 / pack, 4),
            "resumes": log.get("resumes", []), "diverged": diverged, "micro_batch_size": mb,
            "store_path": None, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "train_loss_every_10": log["train_loss"], "grad_norm_every_10": log["grad_norm"]}
    json.dump(conf, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    json.dump(evals_out, open(os.path.join(out_dir, "evals.json"), "w"))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"))
    json.dump(losses, open(os.path.join(out_dir, "losses.json"), "w"), indent=1)  # written last = done marker
    if os.path.exists(ck):
        os.remove(ck)
    print(f"[{rid}] DONE final {primary}={losses[steps_sorted[-1]]:.4f} params={n_params/1e6:.1f}M "
          f"minutes={(time.time()-t_start)/60:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
