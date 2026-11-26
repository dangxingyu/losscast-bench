# LossCast-Bench v1 evaluation spec (EVAL_SPEC)

Version: v1.0-draft, 2026-11-26. Normative.

## 0. Summary

- **Splits.** `train` (public, fit), `val` (public, tuning and sanity only), `test` (hidden, the only split on which
  leaderboard claims are made). v1 test is made only of new runs we produce and never publish.
- **Test parts.** Part A "NCPL-matched" (Marin recipe family on TPU, StepLaw recipe family on GPU, sizes > 430M)
  and Part B "OOD" (new optimizers, schedules, architectures, larger scale, longer training).
- **Two seeds per test config.** The target is the seed-mean curve; the seed-noise floor is computed from the
  seed difference and printed next to every metric.
- **Primary metric:** run-weighted **Curve MAE** (nats) over the last 90% of training, averaged per family, then
  macro-averaged over families with equal weight. Final-loss MAE / RMSE / Spearman rho per family are the
  NCPL-comparable metrics. Huber (delta = 0.01) kept as a secondary metric for continuity with v0.
- **Comparisons** are paired, with bootstrap CIs over configs; "X beats Y" requires the paired 95% CI to exclude 0.
- **Submission:** a predictor (code), run by the eval server inside a sandbox on hidden configs. Only family-level
  aggregates are released.

## 1. Splits and what each is for

| Split | Configs | Ground truth | Use |
|---|---|---|---|
| `train` | public | public | fitting, and all model selection (internal CV) for numbers reported as clean |
| `val` | public | public | tuning, debugging, sanity checks; numbers on val are reported but are **not** leaderboard claims |
| `test` | hidden | hidden | leaderboard only |

- v0 val (1,329 runs: 415 Marin + 694 StepLaw NCPL-OOD > 430M, 220 nanochat d18/d24) stays the v1 val, unchanged,
  so v0 and NCPL numbers stay comparable on it.
- For the **test leaderboard**, predictors may fit on `train` and `val` (both public).
- For a **clean val number** (one we put in a table without a caveat), all model selection (hyper-parameters,
  feature sets, blend weights, early stopping) must use `train` only. Recommended internal split that mimics the
  val shift: fit on runs <= 300M params, select on 300M-430M runs; or grouped K-fold over (source, size, optimizer).
  A number that used val for any choice is labeled `val-selected` wherever it appears.
- v0's 26 private nanochat d26 runs (single seed) are kept as a legacy family `L-NANOCHAT-D26`, reported in its own
  column without a floor, and excluded from the v1 macro average.

## 2. Test design

### 2.1 Families

A **family** = one training pipeline (code + data + tokenizer + eval set) and one recipe space. Every test run
belongs to exactly one family; metrics are aggregated per family.

Part A, NCPL-matched (the regime of NCPL's OOD val: same recipe families, sizes > 430M):

Update 2026-11-26 03:30: the Llama-3 DCLM token cache behind the published Marin runs has lost its data chunks (reads
return token 0 without an error), so the published Marin data cannot be reproduced. `A-MARIN` is replaced by
`A-MARIN-NCC`: the same Marin recipe on Marin's current Nemotron-CC mix, with its own public calibration runs. TPU
capacity tonight allows hidden runs at 300M only (below NCPL's 430M threshold); 520M runs take about 11 h each.

| Family | Pipeline | Recipe space | Sizes | Eval loss |
|---|---|---|---|---|
| `A-MARIN` | Marin optimizer-scaling recipe, Levanter/JAX on TPU | Llama-style; optimizers from Marin's set (AdamW, NAdamW, Muon, SOAP, Kron, Cautious, Lion, Mars, Scion, Sophia, ...); hyper-parameters drawn new (Sobol inside each optimizer's published sweep box) | 520M, 1.2B (Marin's > 430M sizes); 1x-8x Chinchilla tokens | Paloma `c4_en` eval loss, Llama-3 tokenizer (as the published Marin runs) |
| `A-STEPLAW` | StepLaw recipe in PyTorch on GPU | AdamW lr x batch grid around the StepLaw optimum, StepLaw shapes, cosine to min-lr 1e-5 | > 430M | held-out eval loss of the fleet corpus, fixed eval set |

Part B, OOD (each axis is out of the train/val support):

| Family | Axis that is new |
|---|---|
| `B-OPT` | optimizers absent from train/val (e.g. Schedule-Free AdamW, AdEMAMix, Adafactor, Adam-mini, signum) |
| `B-SCHED` | schedules absent or rare in train (WSD with 10-30% decay, sqrt / linear cooldown, constant + cooldown, cyclic) |
| `B-ARCH` | architecture changes (GQA, SwiGLU vs GELU, QK-norm, depth/width aspect extremes, tied vs untied, small MoE) |
| `B-SCALE` | larger than anything public (>= 2B params) |
| `B-LONG` | over-trained (tokens/param >= 80) |

B families can be produced on either fleet; a B family is defined per pipeline (e.g. `B-OPT-gpu`, `B-OPT-tpu`) so
that a predictor is never asked to bridge an unannounced pipeline change.

### 2.2 Calibration runs (public) vs test runs (hidden)

New pipelines have their own loss level (data, tokenizer, eval set). A predictor cannot be expected to guess that
level from nothing, so each family has a **public calibration set** from the same pipeline, and the hidden runs
lie beyond it along the family's test axis:

- `A-MARIN`: the published NCPL Marin runs (130M, 300M in train) are the calibration set, provided the TPU pipeline reproduces Marin's data, tokenizer and eval exactly. The TPU pipeline must be checked by re-running at least
  two published 130M configs and comparing the curves (target: final loss within the published seed spread, or
  within 0.01 nats). If it does not match, `A-MARIN` becomes a new family with its own public calibration runs.
- `A-STEPLAW` and all B families: the fleet publishes calibration runs of the same pipeline (<= 430M for A; the
  in-support side of the axis for B). The largest public size of each family goes to `val`, the rest to `train`.
- A config and all its seeds are either all public or all hidden. Hidden configs must differ from every public
  config (at least one recipe field differs beyond seed).

### 2.3 Seeds and the noise floor

- Every test config is run with **2 seeds**. A seed changes model init and data order; the eval set and the
  eval token positions are fixed per family.
- If one seed fails to finish (crash, preemption not recovered), the config is dropped before the test freezes.
  Divergence that recovers is kept. A config whose seeds differ by > 0.1 nats at the final checkpoint is flagged
  for manual review. If the review finds a pipeline problem, the config is dropped. If it is a training
  instability (one seed blows up and the other does not, as seen at high lr x small batch in the first GPU family),
  the config is kept out of the primary metric, because the seed mean is not a meaningful target, and is reported in
  a separate **stability table**: number of unstable configs per family, and each predictor's curve error against
  each seed. Unstable configs are a real property of the recipe, and predicting them is a later task.
- First measurements (GPU StepLaw-style family, 124M and 200M): the floor is about 0.005 nats at the final step for
  stable configs, and O(1) nats for configs at the edge of stability. Floors are therefore reported over stable
  configs, with the count of unstable ones next to them.
- Public calibration runs: 2 seeds on at least 20% of configs, so the floor is also measured on public data.

### 2.4 Freezing

The test is frozen in a private manifest: run list, family, part, sha256 of every `losses.json` and
`config.json`, freeze time, and the git commit of the scorer. Every result states the manifest version. Adding
runs creates a new manifest version (`v1.1`, ...); results from different versions are never mixed in a table.

### 2.5 Secrecy

Test configs and ground truth live only under maintainer-controlled private storage. They never enter the public repo, the web page, logs that
are published, or any LLM-track transcript that is published. Publicly we describe each family (pipeline, axis,
size range, number of configs, optimizer list), never individual configs.

## 3. Metrics

Notation. Config `c` in family `f`, seeds `s = 1, 2`, checkpoints `t in T_c` (identical for both seeds; step
numbers, eval at fixed token intervals). Ground truth `y_{c,s}(t)` in nats. Target `ybar_c(t) = mean_s y_{c,s}(t)`.
Prediction `p_c(t)` (one prediction per config; the predictor never sees the seed).
Scored checkpoints `T*_c = { t in T_c : t >= 0.1 * total_steps_c }` (the last 90% of training; warmup and the
first steep drop are excluded from the primary metric and reported in a diagnostic). Final checkpoint `t_F` =
largest `t in T_c`.

Per config:
- curve error `e_c = mean_{t in T*_c} |p_c(t) - ybar_c(t)|`
- final error `eF_c = |p_c(t_F) - ybar_c(t_F)|`
- Huber `h_c = mean_{t in T*_c} huber_{0.01}(p_c(t) - ybar_c(t))`
- curve floor `n_c = mean_{t in T*_c} |y_{c,1}(t) - y_{c,2}(t)| / 2`; final floor `nF_c = |y_{c,1}(t_F) - y_{c,2}(t_F)| / 2`.
  (For iid Gaussian seed noise, `|y1 - y2|/2` has the same distribution as the error of a perfect predictor of the
  true mean against the 2-seed mean, so `n_c` estimates the best achievable `e_c`.)

Per family (each config weighs 1, regardless of how many checkpoints it has):
- **Curve MAE** `CMAE_f = mean_c e_c` (primary)
- **Final MAE** `FMAE_f = mean_c eF_c`, **Final RMSE** `sqrt(mean_c eF_c^2)`
- **Final rho**: Spearman correlation over `c in f` between `p_c(t_F)` and `ybar_c(t_F)`
- **Huber** `mean_c h_c`
- **Floors**: `mean_c n_c`, `mean_c nF_c`, and the seed-vs-seed final rho (Spearman of `y_{c,1}(t_F)` vs `y_{c,2}(t_F)`)
- **Excess** `CMAE_f - floor_f`
- Diagnostic: Curve MAE over all checkpoints (including the first 10%).

Aggregates: Part A score = mean of `CMAE_f` over A families; Part B score = mean over B families; **Overall** =
mean over all A and B families (equal weight per family). Same for the floors. The leaderboard ranks on Overall
and shows Part A and Part B next to it, each with its floor.

On val (single seed, no floor except where duplicate configs exist), the same per-run and per-source formulas
apply with `ybar_c = y_c`; sources are `ncpl_marin`, `ncpl_steplaw`, `nanochat`. The pooled all-points Huber of v0
is reported only as a legacy column.

Uncertainty and claims:
- 95% CIs by bootstrap over configs, stratified by family, 2,000 resamples, fixed seed.
- Two predictors are compared with a **paired** bootstrap of the difference on the same configs. A claim "X is
  better than Y on <metric, split>" is made only if the paired 95% CI excludes 0. Otherwise the table says "not
  distinguishable".
- Every table states split, manifest version, number of configs per family, and the floor.

Fail-closed scoring: a submission must give a finite, positive prediction for every requested config and every
checkpoint in `T_c` (all checkpoints, not only `T*_c`); otherwise it is not scored. No partial credit.

## 4. Baselines and NCPL

### 4.1 Retrained baselines 
- Every v0 baseline (chinchilla, chinchilla_refit, xgboost, xgboost_v2, xgboost_ensemble, pca_xgboost, two_stage,
  mlp, xgboost_ultimate) is retrained with **train-only model selection** (section 1). Blend weights and per-source
  routing in `xgboost_ultimate` are re-chosen on the internal train split or the blend is dropped.
- Report on val with v1 metrics plus NCPL's Table-1 columns (final MAE, RMSE, rho per source). The v0 numbers
  (val-selected) appear only in a footnote labeled as such.
- For test, the baseline is refit on train + val with the selected settings frozen, then submitted through the
  same eval server path as any participant.

### 4.2 NCPL
- Run the released checkpoint (HF `OptimizerStudy/NCPL-intermediate`, Qwen3-1.7B base) with the authors' inference
  code (github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law). Pin the HF revision and the code commit.
- **Reproduction check on val** (NCPL-OOD part: 415 Marin + 694 StepLaw): final-loss MAE / RMSE / rho per source
  next to the paper's Table 1. If MAE is off by more than 10% relative, investigate before using NCPL numbers
  anywhere. Also record which data the released checkpoint was trained on (if it saw any of our val runs, its val
  numbers are marked in-sample).
- **Test:** a converter maps each hidden config to NCPL's input format; it runs inside the eval server like any
  submission. NCPL is in-domain on `A-MARIN`, recipe-matched but data-shifted on `A-STEPLAW` (its level is set by
  StepLaw's corpus; we report it and say so), and reported on B families only where its input format can express
  the config (else "n/a", never imputed).
- The headline comparison with NCPL is on Part A, paired, with CIs and the floor.

## 5. Submission interface and eval server

### 5.1 Request and response
The server writes one request per hidden config to `requests.jsonl`:
```json
{"request_id": "q_7f3a...", "family": "A-MARIN", "config": {...config.json without run_id/seed...},
 "files": {"model.py": "...", "optimizer.py": "..."}, "eval_steps": [0, 1000, ...]}
```
- `request_id` is opaque. Only `config.json` and the code files (`model.py`, `optimizer.py`) are given. Logs
  (`train.log`), losses, seeds, wandb ids, run names that encode results are never given.
- The predictor writes `predictions.json` in the standard format, keyed by `request_id`
  (`{"runs": [{"run_id": "q_7f3a...", "predictions": {"0": 10.9, "1000": 4.1, ...}}]}`).

### 5.2 Submission package
A directory with
- `predict` entry point: `python predict.py --requests requests.jsonl --public-data DIR --out predictions.json`
- `requirements.txt` (pinned) or a container image digest
- `submission.json`: name, authors, track (`model` | `T0` | `T1` | `T2`), what data it fit on, whether val was used
  for selection, and for LLM tracks the model id and harness version.

### 5.3 Eval server (`losscast-eval-server`, private machine)
1. Verify the test manifest hashes.
2. Build a sandbox: no network, no GPU (except T2 pilot API), public data read-only, scratch writable, CPU and
   memory caps (model track: 4 CPU cores, 16 GB, 2 CPU-hours total; LLM tracks: see LLM_TRACK.md).
3. Write `requests.jsonl`, run the predictor, enforce caps, keep stdout/stderr privately.
4. Validate fail-closed, score (section 3), bootstrap CIs, compute floors.
5. Write `result.json` (family-level metrics with CIs and floors, manifest version, scorer commit, resource use).
   Only family-level aggregates are released. Per-config errors and predictions are never released.
6. Every scored test submission is logged in a private submission log and listed on the leaderboard
   (no silent best-of-N). At most one test evaluation per submitter per 7 days.

## 6. Reporting rules (page, README, REPORT)
- Leaderboard claims only from test. Val tables carry the label "val (public, tuning split)".
- Every number has its split, metric definition, n per family and the floor next to it.
- Numbers from before v1 that used val for selection are labeled `val-selected (v0)`.
- No test ground truth, test config, or per-run test error appears in any public file.
