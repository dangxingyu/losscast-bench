# fleet/tpu: LossCast v1 TPU data fleet (Marin Iris, Levanter/JAX)

Runs the Marin optimizer-scaling recipe (family `A-MARIN`) as one Iris job per run on idle TPU v4 slices in
us-central2, where Marin's Llama-3 token caches live. Facts about the recipe and how each was established are in
`shared/results/tpudata/marin_recipe_facts.md` (lead integrates them into docs).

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

## Fleet mode (tpufleet, 2026-11-26): many small runs on every TPU family and region

| File | What |
|---|---|
| `fleet.py` | Scheduler: `fill SPEC_DIR...` places pending specs (estimated-cost order, short first) into pools with room (`POOLS`: v4 reserved/preemptible in us-central2, v5p-8/16, v6e-4/8, v5e-4/8 preemptible elsewhere), fills `tpu`, `region(s)`, `per_device_parallelism`, `timeout_s`; backs off pools whose jobs stay pending (`pending_cap`). `sync`, `collect` (curve from the job log -> `assemble.py` -> validator), `report`. Both seeds of a config always use the same data source. |
| `make_subset.py` | CPU job: stratified subset of a Levanter cache (256 evenly spaced blocks of whole documents over the document index; provenance in `losscast_subset.json`). |
| `copy_subset.py` | CPU job: server-side copy of the subset and the three Paloma eval caches into another regional bucket. |
| `status_md.py` | Writes the fleet status file (counts only; no hidden configs or losses). |
| `design/make_public.py`, `design/sobol.py` | The public A-MARIN-NCC fleet design (512 scrambled-Sobol configs, 12 dims) and a dependency-free Sobol generator. |

Data outside us-central2: Marin's Nemotron-CC caches (13 TB) exist only in us-central2. Data mix `nemotron_sub` is a
stratified 23.6B-token subset of the same nine components (same mix weights; largest component share 0.4% of its
source), copied with the Paloma eval caches to each TPU region under `$LOSSCAST_SUBSET_PREFIX`. Jobs with region
"any" resolve their in-region bucket at start (`LOSSCAST_REGION_BUCKETS`) and keep checkpoints in-region.
Runs record `data.dataset` = `nemotron_cc_mix` (full) or `nemotron_cc_mix_sub24b` (subset); config_id includes the
data source, `meta.design_config_id` links a run to its design point. Subset runs are family **A-MARIN-NCCS**:
paired full-vs-subset runs (same config and seed) show 0.006-0.05 nats lower c4_en loss on the subset, beyond seed
noise (block sampling is less diverse than document sampling), so the subset is a separate data source.
