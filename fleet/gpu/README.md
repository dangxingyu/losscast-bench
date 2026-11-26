# LossCast-Bench v1 GPU fleet (`fleet/gpu`)

PyTorch pipeline that packs many small pretraining runs onto single GPUs and writes DATA_FLEET run
directories. One pipeline for every GPU family: GPT-NeoX-20B tokenizer, DCLM-baseline-1.0 training stream,
primary eval `dclm_heldout` (2^21 held-out DCLM tokens), secondary eval `c4_en` (2^21 tokens of C4-en
validation), evals at step 0, every `eval_every_tokens` and the final step.

| File | Role |
|---|---|
| `setup_pod.sh` | idempotent: venv `/root/venv` with CUDA torch (aarch64 cu128), numpy, tokenizers, pyarrow |
| `prep_data.py` | idempotent: tokenises the fixed train stream and the two eval sets into `/root/cache/tok` (+ manifest with sha256) |
| `model.py` | the model that ran (Llama-style or StepLaw-style via config fields), exact init |
| `optimizer.py` | AdamW / NAdamW / Cautious / Lion / MARS / Muon and the LR schedules (cosine, linear, WSD, constant) |
| `train.py` | one run: spec -> run dir (`config.json`, `losses.json`, `evals.json`, `meta.json`); checkpoints and resumes |
| `run_queue.py` | packs a queue of specs on one GPU (K concurrent processes), skips finished runs, resumes partial ones |
| `fleet.py` | shapes, spec construction, `config_id`, run ids |
| `design_steplaw.py` | the `gpu-steplaw` design (Sobol over lr x batch per size); hidden configs need the private seed |
| `assemble.py` | (login machine) turns returned run dirs into DATA_FLEET dirs with `model.py`/`optimizer.py`, routes public/hidden |
| `bench.py`, `smoke.py`, `smoke.sh` | throughput benchmark; pipeline smoke test (2 seeds + kill/resume) |

| `design_sched.py`, `design_opt.py` | `B-SCHED-gpu` and `B-OPT-gpu` designs (hidden parts need the private seed) |
| `pilot.py` | T2 pilot runner interface: validate, meter FLOPs, queue, fetch |
| `analyze_steplaw.py` | public-run summary + figures -> `notes/results/` (`FAMILY=` env selects the family) |
| `analyze_blowups.py`, `fig_noise.py` | blow-up anatomy (loss + grad norm) and the noise-reference bar chart |
| `env.local.sh.example` | the `LOSSCAST_*` path variables (copy to the git-ignored `env.local.sh`) |
| `launch.sh` | sends N one-hour blocks to a card via `mk exec`; `priv:` queues travel inside the command |

## Paths

No internal paths are hard-coded. The login-side tools read: `LOSSCAST_WORKSPACE` (directory containing
`engine/` and `notes/`), `LOSSCAST_EXECS` (returned job outputs, `*/out/runs/<run_id>/`), `LOSSCAST_PUBLIC_DIR`
(public run directories), `LOSSCAST_PRIVATE_DIR` (hidden runs, hidden queues, design secret; never public),
optionally `LOSSCAST_REPO`. Copy `env.local.sh.example` to `env.local.sh` (git-ignored) and source it.
On the GPU node everything lives under `/root` (venv, token pools, checkpoints, results).

## Reproduce

On a GPU node (one process group per GPU):
```
bash setup_pod.sh && /root/venv/bin/python prep_data.py --train_tokens 3e9   # venv + token pools (~10 min)
/root/venv/bin/python smoke.py ...; bash smoke.sh                             # pipeline smoke test (2 seeds + kill/resume)
/root/venv/bin/python bench.py sl72m,sl451m adamw 64                           # throughput
```
On the login machine (writes queues; hidden queues go to the private directory):
```
python design_steplaw.py <code_commit> queues <public_design_dir> <private_dir>
python design_sched.py   <code_commit> <private_dir> <public_design_dir>
python design_opt.py     <code_commit> <private_dir> <public_design_dir> queues
./launch.sh CARD K MINUTES NBLOCKS queues/<public>.jsonl priv:<private_dir>/<hidden>.jsonl ...
python assemble.py          # returned runs -> $LC_PUBLIC_OUT | $LC_PRIVATE_OUT (+ checks)
python analyze_steplaw.py   # notes/results/gpu-steplaw_public_summary.json + figures
```
Each block runs `run_queue.py <queues...> --k K --minutes 60`: finished runs come back in the job output,
unfinished ones are checkpointed in `/root/ckpt` and resumed by any later block (claims prevent double runs).
Determinism: the data order is a function of (seed, step); GPU kernels are not bit-deterministic, so a resumed
run differs from an uninterrupted one by ~1e-3 nats at the end (smoke test), below the seed spread (~5e-3).
