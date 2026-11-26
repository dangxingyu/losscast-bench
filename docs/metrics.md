# LossCast-Bench metrics (v1)

Normative definition: [spec/EVAL_SPEC.md](../spec/EVAL_SPEC.md), section 3. This page restates it.

## Per config

For config `c` with checkpoints `T_c`, the scored checkpoints are the last 90% of training,
`T*_c = { t in T_c : t >= 0.1 * total_steps }`, and `t_F` is the final checkpoint. On the hidden test each config
is trained with two seeds and the target is the seed mean `ybar_c(t)`; on public data with one seed the target
is the curve itself.

| Quantity | Definition |
|---|---|
| curve error | `e_c = mean over t in T*_c of |p_c(t) - ybar_c(t)|` (nats) |
| final error | `eF_c = |p_c(t_F) - ybar_c(t_F)|` |
| Huber | `mean over t in T*_c of huber_0.01(p_c(t) - ybar_c(t))` |
| curve floor | `n_c = mean over t in T*_c of |y_c,1(t) - y_c,2(t)| / 2` |
| final floor | `nF_c = |y_c,1(t_F) - y_c,2(t_F)| / 2` |

`huber_d(x) = x^2 / 2` if `|x| <= d`, else `d (|x| - d/2)`, with `d = 0.01` as in NCPL.

## Per family (or per source on public data)

Each config weighs 1, however many checkpoints it has.

| Metric | Definition |
|---|---|
| **Curve MAE** (primary) | mean of `e_c` |
| Final MAE, Final RMSE | mean of `eF_c`, root of mean of `eF_c^2` |
| Final rho | Spearman correlation of `p_c(t_F)` and `ybar_c(t_F)` over configs |
| Huber | mean of the per-config Huber |
| Floors | mean of `n_c`, mean of `nF_c`; seed-vs-seed Spearman of final losses |
| Diagnostic | Curve MAE over all checkpoints, including the first 10% |

Overall score: the mean of family Curve MAEs with equal weight per family, reported for Part A, Part B and both.

## Uncertainty and comparisons

95% intervals come from a bootstrap over configs, stratified by family (2,000 resamples, fixed seed). Two
predictors are compared on the same configs with a paired bootstrap of the difference; one is called better only
if that interval excludes zero.

## Validation rules (fail-closed)

A prediction file must contain every requested run and every checkpoint in `T_c` (all checkpoints, also those
before 10%), with finite positive values. Otherwise it is not scored.

```bash
losscast-score -p predictions.json --split val
losscast-score -p A.json --compare B.json --split val
```

## Legacy v0 metric

v0 ranked by Huber pooled over all (run, step) pairs. Because StepLaw runs have about 90 checkpoints and Marin
runs about 24, pooled metrics weight StepLaw several times more per run. The pooled Huber, R² and MAPE are still
printed as legacy columns for comparison with v0 numbers.
