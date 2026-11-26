# fleet/tpu: LossCast v1 TPU data fleet (Marin Iris, Levanter/JAX)

Runs the Marin optimizer-scaling recipe (family `A-MARIN`) as one Iris job per run on idle TPU v4 slices in
us-central2, where Marin's Llama-3 token caches live. Facts about the recipe and how each was established are in
`docs/data.md` (Marin recipe section).

| File | What |
|---|---|
| `lc_train.py` | Entry point run on the TPU (`python -m losscast_tpu.lc_train`, spec in `$LC_SPEC`). Builds a Levanter `TrainLmConfig` directly (no Marin executor): Llama (32 layers, FF 4d, untied, vocab 128256), DCLM mix train caches, Paloma eval caches, fp32 params / bf16 compute, checkpoints and `curve.json` under `$LOSSCAST_GCS_ROOT/<split>/<run>/`. Restarted tasks resume from the latest checkpoint. Eval losses are also printed as `LOSSCAST_EVAL {json}` lines. |
| `lc_submit.py` | Login-node tool: bundles Marin at a fixed commit plus `lc_train.py`, submits `losscast-tpu-<run>` jobs (`--priority batch`, `--secret-behavior isolate`, at most 8 live), and gives status, logs, cancel (own jobs only) and `collect` (parses LOSSCAST_EVAL lines from the job log). |
| `assemble.py` | Spec + collected curve -> standard run directory (`config.json`, `losses.json`, `evals.json`, `model.py`, `optimizer.py`, `meta.json`; DATA_FLEET section 2). |
| `model.py` | Faithful PyTorch rewrite of the Levanter Llama that ran (`code_kind: rewrite`); init and RoPE as in haliax/Levanter. |
| `idle.py` | Summarizes `iris rpc controller list-workers` output: idle vs busy TPU slices per scale group. |

Hidden-test design files and generators are not in the repo: they live only under `private/tpudata/design/`.

## Operator runbook

All commands run on the login node from `fleet/tpu/` (light CPU; they only call the Iris CLI). First export the
variables listed in `lc_submit.py`'s docstring (keep them in a git-ignored local env file):

```bash
python lc_submit.py status                       # every losscast-tpu-* job and its state
python lc_submit.py logs repro-adamw-130m-s0 50   # tail of the latest job for that run id
python lc_submit.py collect repro-adamw-130m-s0  # LOSSCAST_EVAL lines -> $LOSSCAST_WORKSPACE/state/<run>.curve.json
python compare_repro.py                          # reproduction table vs the published NCPL Marin curves
python assemble.py SPEC.json CURVE.json OUT_ROOT --split public   # standard run directory
python lc_submit.py cancel RUN_ID                # cancels only our own losscast-tpu job for that run id
```

Public reproduction specs live in the operator's workspace (`specs/repro/`). Hidden specs live only in the
private directory, and their assembled run directories go to `private/tpudata/` (never `shared/`). Every
run also writes `curve.json` and `run_config.json` next to its checkpoints in
`$LOSSCAST_GCS_ROOT/{public,private}/<run>/`, so a curve survives log expiry.
