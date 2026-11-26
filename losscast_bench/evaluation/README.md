# v1 evaluation (`losscast_bench.evaluation`)

| Module | What |
|---|---|
| `v1.py` | the scorer: strict parsing, fail-closed validation, per-config errors, family / macro / Part A-B aggregates, 2-seed floors, stratified and paired bootstrap |
| `targets.py` | ground truth as `Target`s: public splits (`targets_from_split`, optional seed pairing by `config_id`) or a frozen test manifest with sha256 verification (`targets_from_manifest`) |
| `requests.py` | what a predictor is given: `requests.jsonl` (allowlisted config keys and files, opaque ids, the exact step grid) and helpers so `RunConfig` predictors answer on that grid |
| `server.py` | the eval server: requests -> sandboxed predictor -> fail-closed scoring in request-id space -> `result.json` (family aggregates only) + private per-config file + append-only `submissions.log`; 7-day test rate limit |
| `fleet.py` | DATA_FLEET run checks (`check_run`) and test freezing (`freeze_manifest`: seeds paired by family + config_id, drop rules, hashes) |
| `ncpl_convert.py` | LossCast config -> NCPL input (exact on all public NCPL runs except Marin data size on 188 runs) |

CLIs: `scripts/score_v1.py` (score a file; `--compare` for paired; `--manifest` for test; `--pair-seeds`),
`scripts/eval_server.py`, `scripts/freeze_test_manifest.py`, `scripts/validate_v1_run.py`,
`scripts/check_ncpl_converter.py`, `scripts/retrain_baselines.py`, `scripts/fit_final_baselines.py`.

## Metric (EVAL_SPEC s3)
Per config: Curve MAE over checkpoints `t >= 0.1 * total_steps` against the seed-mean curve; final-step absolute
error; Huber (delta 0.01) over the same checkpoints; Curve MAE over all checkpoints (diagnostic). With 2 seeds:
floor `mean |y1 - y2| / 2` (same distribution as the error of a perfect predictor of the true mean, for iid Gaussian
seed noise), final floor, and the seed-vs-seed final rho. Per family every config weighs 1 (Curve MAE, Final MAE /
RMSE / Spearman rho, Huber, floors, excess); macro = mean over families; Part A / Part B macros from the manifest.
CIs: 2,000 bootstrap resamples of configs within each family, seed 0. Paired comparisons resample the same configs
for both predictors; a difference is called only when the 95% CI excludes 0. The v0 pooled all-points Huber is kept as
a legacy column.

## Fail-closed
A submission is scored only if it has exactly the requested config ids, and for each exactly the requested steps
(all of `T_c`, not only the last 90%), every value a finite real number in (0, 100]. Duplicate ids or steps, string
values, NaN/Infinity, missing or extra anything -> `SubmissionError` listing every problem; no partial credit.
