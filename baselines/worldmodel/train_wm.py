#!/usr/bin/env python3
"""Fine-tune an LLM into a loss world model (one run = recipe prefix + K query blocks, scalar head).

Protocol: fit on train minus the internal dev split, evaluate dev every --eval-every epochs (all selection uses dev);
optionally refit on all of train for the selected number of epochs (--refit-epochs) and predict val once.

    python train_wm.py --name ctrl --families ncpl --mode ncpl --query ncpl --loss mse --baseline ncpl \
        --s1-epochs 2 --s2-epochs 20 --out $MK_EXEC_OUT/ctrl

Outputs in --out: log.jsonl (per eval), dev_preds_*.json.gz, val_preds.json.gz, result.json.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer  # noqa: E402
from wm.data import Renderer, chin, fit_chinchilla, load_runs, nd_of, train_steps  # noqa: E402
from wm.evalutil import predict, save_preds, score_runs, summary  # noqa: E402
from wm.model import ScalingLawForecaster, collate, collate_causal  # noqa: E402
from wm.baseline import CurveBaseline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--out", required=True, help="small outputs (logs, result.json); keep < 2 MB")
ap.add_argument("--pred-dir", default="", help="where prediction files go (default /root/wm_out/NAME, pod-local)")
ap.add_argument("--base", default="/root/cache/models/Qwen3-1.7B")
ap.add_argument("--families", default="ncpl", help="ncpl | all | comma list of families")
ap.add_argument("--mode", default="ncpl", help="ncpl | json | json+code")
ap.add_argument("--query", default="ncpl", help="ncpl | tok")
ap.add_argument("--baseline", default="ncpl", help="ncpl (final-size Chinchilla per family) | curve (L(N, D(t)) fit)")
ap.add_argument("--loss", default="mse", help="mse | huber")
ap.add_argument("--huber-delta", type=float, default=0.01)
ap.add_argument("--steps-rule", default="ncpl", help="ncpl | tail | mix")
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--s1-epochs", type=float, default=2)
ap.add_argument("--s1-lr", type=float, default=5e-5)
ap.add_argument("--s2-epochs", type=float, default=20)
ap.add_argument("--s2-lr", type=float, default=1e-5)
ap.add_argument("--warmup-frac", type=float, default=0.05)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--bs", type=int, default=32, help="runs per step")
ap.add_argument("--max-tokens", type=int, default=0, help="if > 0, cap tokens per micro-batch (grad accumulation)")
ap.add_argument("--eval-every", type=float, default=2)
ap.add_argument("--refit", action="store_true", help="after the dev run, refit on all train for the dev-best epoch")
ap.add_argument("--no-dev", action="store_true", help="train on all train directly (epochs fixed in advance)")
ap.add_argument("--lora", type=int, default=0)
ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--base-dtype", default="fp32", help="fp32 | bf16 (frozen base for LoRA on large models)")
ap.add_argument("--grad-ckpt", action="store_true")
ap.add_argument("--fused", action="store_true", help="fused AdamW (less temporary memory; used for 8B)")
ap.add_argument("--code-chars", type=int, default=12000)
ap.add_argument("--train-frac", type=float, default=1.0, help="subsample the fit runs (learning curves)")
ap.add_argument("--exclude", default="", help="comma list of families to drop from training (ablations)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fleet-frac", type=float, default=1.0, help="subsample the fleet (lcv1) fit runs by config id (learning curves)")
ap.add_argument("--include-val", action="store_true", help="also fit on val (test-leaderboard model; val numbers become in-sample)")
ap.add_argument("--time-budget", type=float, default=0, help="seconds; stop stage-2 training (and eval) once exceeded")
ap.add_argument("--attn", default="block", help="block (exact NCPL equivalence) | causal (queries also see earlier queries; fast for long prefixes)")
ap.add_argument("--save-ckpt", action="store_true", help="save the refit model to /root/ckpt_NAME.pt (+ .json)")
ap.add_argument("--eval-val-each", action="store_true", help="also score val at each eval (logged, NOT used)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
PD = a.pred_dir or f"/root/wm_out/{a.name}"
os.makedirs(PD, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
LOG = open(Path(a.out) / "log.jsonl", "a")


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw), flush=True)
    LOG.write(json.dumps(kw) + "\n"); LOG.flush()


T0 = time.time()
VAL_AT_BEST = [None]
runs, code = load_runs()
if a.families == "ncpl":
    runs = [r for r in runs if r["family"] in ("ncpl_marin", "ncpl_steplaw")]
elif a.families != "all":
    keep = set(a.families.split(","))
    runs = [r for r in runs if r["family"] in keep]
train_all = [r for r in runs if r["split"] == "train"]
dev = [r for r in train_all if r["dev"]]
fit = [r for r in train_all if not r["dev"]]
val = [r for r in runs if r["split"] == "val"]
if a.include_val:
    train_all = train_all + val
if a.exclude:
    ex = set(a.exclude.split(","))
    fit = [r for r in fit if r["family"] not in ex]
    train_all_fit = [r for r in train_all if r["family"] not in ex]
else:
    train_all_fit = train_all
if a.fleet_frac < 1:
    import hashlib
    def _keep(r):
        if r["family"] in ("ncpl_marin", "ncpl_steplaw", "nanochat"):
            return True
        key = (r["config"].get("config_id") or r["run_id"]) + f"/{a.seed}"
        return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < 1000 * a.fleet_frac
    fit = [r for r in fit if _keep(r)]
if a.train_frac < 1:
    rng = np.random.RandomState(a.seed)
    fit = [r for r in fit if rng.rand() < a.train_frac]

tok = AutoTokenizer.from_pretrained(a.base)
rend = Renderer(tok, mode=a.mode, query=a.query, code=code, code_chars=a.code_chars)
PK = {"causal": True, "qchunk": a.k} if a.attn == "causal" else {}


def make_baseline(fit_runs):
    if a.baseline == "ncpl":
        P = fit_chinchilla(fit_runs)
        return lambda r: (lambda s, c=chin(P[r["family"]], *nd_of(r)): c)
    cb = CurveBaseline().fit(fit_runs)
    return cb.fn


def lengths_report():
    L = [len(rend.prefix(r)[0]) for r in fit[:2000:7]]
    return {"prefix_tokens_mean": float(np.mean(L)), "prefix_tokens_max": int(np.max(L))}


def run_training(fit_runs, epochs1, epochs2, eval_runs, tag):
    base_fn = make_baseline(fit_runs)
    model = ScalingLawForecaster(a.base, dtype=torch.bfloat16 if a.base_dtype == "bf16" else torch.float32, lora={"r": a.lora, "targets": a.lora_targets.split(",")} if a.lora else None,
                                 grad_ckpt=a.grad_ckpt).cuda()
    # residual targets
    rbase = {r["run_id"]: base_fn(r) for r in fit_runs + eval_runs + val}

    def make_item(r, rng):
        steps = train_steps(r, k=a.k, rng=rng, rule=a.steps_rule)
        ms = rend.max_step(r)
        b = rbase[r["run_id"]]
        tg = [r["losses"][s] - b(s) for s in steps]
        return (rend.prefix(r), [rend.qblock(s / ms) for s in steps], tg)

    def lossf(pred, tg):
        e = pred.float() - tg
        if a.loss == "mse":
            return (e ** 2).mean()
        d = a.huber_delta
        ae = e.abs()
        return torch.where(ae <= d, 0.5 * e ** 2, d * (ae - 0.5 * d)).mean() / d  # scaled so grads are O(1)

    rng = np.random.RandomState(a.seed)
    hist = []
    steps_per_epoch = math.ceil(len(fit_runs) / a.bs)
    best = (float("inf"), None)
    epoch_counter = 0.0
    for stage, E, lr, freeze in (("s1", epochs1, a.s1_lr, True), ("s2", epochs2, a.s2_lr, False)):
        if E <= 0:
            continue
        for n, p in model.named_parameters():
            if n.startswith("base."):
                p.requires_grad = (not freeze) and (not a.lora or "lora_" in n)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.wd, betas=(0.9, 0.99), fused=a.fused or None)
        total = int(steps_per_epoch * E)
        warm = max(1, int(total * (0.1 if stage == "s1" else a.warmup_frac)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / warm) * max(0.0, 1 - s / total))
        step = 0
        next_eval = a.eval_every
        ep_in_stage = 0.0
        while step < total:
            order = rng.permutation(len(fit_runs))
            for i in range(0, len(order), a.bs):
                if step >= total:
                    break
                model.train()
                items = [make_item(fit_runs[j], rng) for j in order[i:i + a.bs]]
                # micro-batching by token budget
                mbs = [items]
                if a.max_tokens:
                    ln = lambda it: len(it[0][0]) + sum(len(q[0]) for q in it[1])
                    if a.attn == "causal":
                        items = sorted(items, key=ln)
                    mbs, cur, cmax = [], [], 0
                    for it in items:
                        l = ln(it)
                        if cur and max(cmax, l) * (len(cur) + 1) > a.max_tokens:  # padded size
                            mbs.append(cur); cur, cmax = [], 0
                        cur.append(it); cmax = max(cmax, l)
                    mbs.append(cur)
                nq = sum(len(it[2]) for it in items)
                opt.zero_grad(set_to_none=True)
                tot_loss = 0.0
                for mb in mbs:
                    batch = (collate_causal if a.attn == "causal" else collate)(mb)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model.forward_packed(batch)
                    l = lossf(pred, batch["tg"]) * (len(batch["tg"]) / nq)
                    l.backward()
                    tot_loss += l.item()
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); step += 1
                if a.time_budget and time.time() - T0 > a.time_budget and step < total:
                    log(tag=tag, stopped_by_time_budget=True, step=step, total=total)
                    step = total
                if step % 20 == 0:
                    log(tag=tag, stage=stage, step=step, total=total, loss=tot_loss, gn=float(gn),
                        lr=sched.get_last_lr()[0])
                ep_in_stage = step / steps_per_epoch
                if stage == "s2" and eval_runs and (ep_in_stage >= next_eval - 1e-9 or step == total):
                    next_eval += a.eval_every
                    ep = epoch_counter + ep_in_stage
                    P = predict(model, rend, eval_runs, None, residual_fn=base_fn, **PK)
                    s = summary(score_runs(P, eval_runs))
                    rec = {"tag": tag, "epoch": round(ep, 2), "eval": s}
                    Pv = None
                    if a.eval_val_each and val and s["macro_cmae"] < best[0]:  # val only at new dev bests (logged, unused)
                        Pv = predict(model, rend, val, None, residual_fn=base_fn, **PK)
                        rec["val_unused"] = summary(score_runs(Pv, val))
                    log(**rec)
                    hist.append((ep, s["macro_cmae"], rec.get("val_unused", {}).get("macro_cmae")))
                    if s["macro_cmae"] < best[0]:
                        best = (s["macro_cmae"], ep)
                        save_preds(P, f"{PD}/{tag}_preds_best.json.gz")
                        if Pv is not None:  # val at the dev-selected epoch (selection used dev only)
                            save_preds(Pv, f"{PD}/val_preds_devbest.json.gz")
                            VAL_AT_BEST[0] = summary(score_runs(Pv, val, n_boot=1000))
        epoch_counter += E if stage == "s2" else 0
    return model, base_fn, hist, best


res = {"args": vars(a), "n_fit": len(fit), "n_dev": len(dev), "n_val": len(val)}
res.update(lengths_report())
log(**{k: v for k, v in res.items() if k != "args"})
if not a.no_dev:
    model, base_fn, hist, best = run_training(fit, a.s1_epochs, a.s2_epochs, dev, "dev")
    res["dev_hist"] = hist
    res["dev_best"] = {"macro_cmae": best[0], "epoch": best[1]}
    res["dev_last"] = hist[-1] if hist else None
    res["val_at_dev_best"] = VAL_AT_BEST[0]
    if not a.refit:
        # no refit: val from the final model (its epoch count was fixed in advance) and from... only the final
        P = predict(model, rend, val, None, residual_fn=base_fn, **PK)
        save_preds(P, f"{PD}/val_preds_fitonly.json.gz")
        res["val_fitonly_final"] = summary(score_runs(P, val, n_boot=1000))
    del model; torch.cuda.empty_cache()
if a.refit or a.no_dev:
    E2 = a.s2_epochs if a.no_dev else max(a.eval_every, res["dev_best"]["epoch"])
    res["refit_s2_epochs"] = E2
    model, base_fn, _, _ = run_training(train_all_fit, a.s1_epochs, E2, [], "refit")
    P = predict(model, rend, val, None, residual_fn=base_fn, **PK)
    save_preds(P, f"{PD}/val_preds.json.gz")
    res["val"] = summary(score_runs(P, val, n_boot=1000))
    Pd = predict(model, rend, dev, None, residual_fn=base_fn, **PK)
    res["dev_insample"] = summary(score_runs(Pd, dev))
    if a.no_dev or a.save_ckpt:
        torch.save(model.state_dict(), f"/root/ckpt_{a.name}.pt")
        bl = CurveBaseline().fit(train_all_fit).P if a.baseline == "curve" else fit_chinchilla(train_all_fit)
        json.dump({"args": vars(a), "baseline_params": bl, "families_seen": sorted({r["family"] for r in train_all_fit})},
                  open(f"/root/ckpt_{a.name}.json", "w"), indent=1)
res["time_s"] = time.time() - T0
json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
log(done=True, val=res.get("val") or res.get("val_fitonly_final"))
