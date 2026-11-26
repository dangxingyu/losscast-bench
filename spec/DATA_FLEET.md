# LossCast-Bench v1 data fleet standard (DATA_FLEET)

Version: v1.0-draft, 2026-11-26. Normative.
section 2 (families, calibration vs hidden, seeds, freezing, secrecy).

## 1. What "clean" means (checklist every run must pass)

1. One pipeline per family: fixed code commit, data source and mix, tokenizer, eval set(s). Any change = new family.
2. Fixed held-out eval set per family (same documents, same order, evaluated in full at every eval), >= 2M tokens
   for the primary eval set. Losses are mean token cross-entropy in nats. Exception: a family that must match a
   published family keeps that family's eval set even if it is smaller (A-MARIN uses Paloma `c4_en`, as the
   published Marin runs do).
3. Eval at **fixed token intervals**: step 0, then every `eval_every_tokens` tokens, and always at the final step.
   Choose `eval_every_tokens` per family so every run has >= 20 evals (typical: total_tokens / 40, rounded).
4. Complete config: every field in the standard `config.json` filled (no nulls for fields that apply), plus the
   fleet fields of section 2. `model.py` (and `optimizer.py` if not plain AdamW) are the code that actually ran,
   or a faithful self-contained PyTorch rewrite for JAX runs (state which in `code_kind`).
5. Seeds: seed changes init and data order; eval set fixed. Hidden test configs: 2 seeds always. Public
   calibration configs: 2 seeds on >= 20%.
6. Design: a space-filling design (scrambled Sobol, fixed seed, recorded) over the family's box: size,
   width/depth, lr, wd, batch, warmup/schedule, optimizer family, seq len, data mix, as applicable. The design file
   and the public/hidden assignment are written **before** runs start (`design.json`, section 4).
7. Preemption tolerance: checkpoint to the store, resume deterministically (data order is a function of step and
   seed). Record every resume step in `meta.json`. A visible discontinuity at a resume (> 3x the seed spread) =
   the run is flagged and not used for test.

## 2. Run directory

```
<run_id>/
  config.json    standard schema (docs/data.md) + fleet fields below
  losses.json    {"<step>": loss} on the family's PRIMARY eval set, every eval step incl. 0 and final
  evals.json     {"tokens": {"<step>": tokens_seen}, "<eval_set>": {"<step>": loss}, ..., "train_loss_smoothed": {...}}
  model.py       code that ran (or faithful rewrite), self-contained
  optimizer.py   if the optimizer is not torch AdamW
  meta.json      family, config_id, seed, split ("public" | "hidden"), code_repo, code_commit, code_kind,
                 hardware, wall time, accelerator-hours, resumes, store path, created time
```
Fleet fields in `config.json` (top level): `family`, `config_id` (sha1 of the canonical config without
run_id/seed, first 12 hex), `seed`, `eval_every_tokens`, `n_params` (total) and `n_params_nonembed`, `code_repo`,
`code_commit`. `data.eval_dataset` names the primary eval set; `data.tokenizer` is the HF name.

Run id: `lcv1_<family>_<size>_<short-recipe>_<config_id[:6]>_s<seed>` (e.g.
`lcv1_gpu-steplaw_470m_lr2e-3_bs256_3fa91c_s1`). Hidden runs use the same scheme but are never published.

Validate every public run with `python scripts/validate_contribution.py --run-id ... --split train` (or the v1
validator when harness lands it). Additional fleet checks: losses finite; step 0 and final present; final step =
`schedule.total_steps`; `n_params` from `model.py` matches config within 1%; two seeds share `config_id`.

## 3. Where things go

Public runs (small JSON + code) go to `data/train/` (the largest public size of each family to `data/val/`). Hidden test runs, checkpoints and large artifacts go only to maintainer-controlled private storage. Hidden configs or curves never appear in this repository, the project page, or public logs.

## 4. design.json
```json
{"family": "gpu-steplaw", "pipeline": {"code_repo": "...", "code_commit": "...", "data": "...", "tokenizer": "...",
 "eval_sets": {"primary": "...", "others": [...]}, "eval_every_tokens": 0},
 "box": {"lr": [1e-4, 1e-2, "log"], "batch_tokens": [...], "...": "..."},
 "sobol": {"scramble_seed": 0, "n": 64}, "seeds": [1, 2],
 "configs": [{"config_id": "...", "split": "public|hidden", "params": {...}}]}
```
Hidden `configs` entries go only into the private copy; the public copy lists the box and the public configs.
