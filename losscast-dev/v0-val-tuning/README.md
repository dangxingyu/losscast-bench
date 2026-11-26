# v0 validation-tuning scripts (kept for the record)

These scripts produced the v0 `xgboost_ultimate` blend and its feature set. They fit on `train` and select
variants, blend ratios and hyper-parameters by their score on the public `val` split (the 415 Marin and 694
StepLaw runs above 430M params), so numbers obtained with them are **val-selected** and are not clean
comparisons (see `spec/EVAL_SPEC.md`, section 1). `_sweep_marin.py` used a pseudo-OOD holdout inside train for
the Optuna part, but its final selection still read val.

They were moved here from `scripts/` in v1. They expect to be run from the repository root
(`python losscast-dev/v0-val-tuning/_ablate.py`) and are not maintained.
