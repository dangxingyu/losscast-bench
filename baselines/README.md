# Baselines

Reference predictors for LossCast-Bench. Each takes `RunConfig`s and returns a loss at every requested eval step.
All are scored with the same v1 scorer (`losscast_bench/evaluation`, `scripts/score_v1.py`).

## v1 results on `val` (public tuning split; not leaderboard claims)

Metric: EVAL_SPEC s3 **Curve MAE** (nats) over the last 90% of training, each run weighs 1, 95% bootstrap CI over
runs; val has one seed per run, so there is no seed floor (see the config-identical spread below). Val = NCPL's
OOD val (415 Marin + 694 StepLaw, all > 430M params) + 220 nanochat d18/d24. Repo data at commit 8efe3732 (after
both Marin config fixes).

**Train-only model selection** (`scripts/retrain_baselines.py`): an internal split of train mimics the val shift
(fit on Marin 130M / StepLaw <= 242M / nanochat d8; select on Marin 300M / StepLaw 372M / nanochat d12); every
hyper-parameter, blend weight and correction is chosen by Curve MAE on the select part, then refit on all of
train; val is used once. This size split was fixed before looking at val and is the primary protocol. As a
robustness check, `xgboost_ultimate`'s blend was also chosen by grouped 5-fold CV on train (groups = source x size
x optimizer), the other protocol EVAL_SPEC allows. The v0 feature sets and defaults were developed while looking
at val, which neither protocol can undo; the grids include the v0 defaults.

| method | what | Marin | StepLaw | nanochat | macro |
|---|---|---|---|---|---|
| `chinchilla` | Hoffmann coefficients, no fit | 0.4599 [0.4552, 0.4649] | 0.4867 [0.4763, 0.4973] | 0.8189 [0.7856, 0.8506] | 0.5885 |
| `chinchilla_refit` | L(N,D) fit on train | 0.5143 [0.5086, 0.5202] | 0.3344 [0.3276, 0.3409] | 0.8513 [0.8180, 0.8850] | 0.5667 |
| `xgboost` | GBT on config + Chinchilla feature; grid picked 600 trees / depth 10 | 0.0751 [0.0718, 0.0786] | 0.0444 [0.0406, 0.0485] | 0.2710 [0.2533, 0.2885] | 0.1302 |
| `xgboost_v2` | xgboost + 12 features; grid picked 300 / depth 6 | 0.0812 [0.0778, 0.0847] | 0.0429 [0.0394, 0.0465] | 0.3492 [0.3347, 0.3640] | 0.1577 |
| `xgboost_ensemble` | separate Marin / StepLaw v2 heads (defaults) | 0.0631 [0.0585, 0.0676] | 0.0395 [0.0355, 0.0436] | 0.4219 [0.3996, 0.4444] | 0.1748 |
| `two_stage` | final-loss GBT x curve-shape GBT (defaults) | 0.1292 [0.1241, 0.1344] | 0.0524 [0.0489, 0.0561] | 1.1227 [1.0694, 1.1701] | 0.4348 |
| `pca_xgboost` | PCA(8) of log-residual curves + GBT coefficients; grid picked 8 PCs | 0.0342 [0.0320, 0.0366] | 0.1170 [0.1127, 0.1213] | 0.5131 [0.4881, 0.5382] | 0.2214 |
| `xgboost_ultimate` | per-source heads; **size-split** selection (pre-registered primary): pure PCA for Marin and StepLaw, no nanochat correction | 0.0565 [0.0535, 0.0594] | 0.0319 [0.0280, 0.0361] | 0.2185 [0.2024, 0.2346] | 0.1023 |
| `xgboost_ultimate_kfold` | same heads; **grouped 5-fold CV** selection on train (alternative protocol): Marin 75% CatBoost + 25% PCA | 0.0272 [0.0256, 0.0288] | 0.0319 [0.0280, 0.0361] | 0.2185 [0.2024, 0.2346] | 0.0925 |
| `mlp` | 3-layer MLP; **rejected** by the fail-closed scorer (negative losses on 2 nanochat d24 runs) | 0.0754 [0.0646, 0.0868] | 0.0854 [0.0784, 0.0930] | n/a | n/a |
| `NCPL-intermediate` | released NCPL checkpoint, curve queries (not retrained by us) | 0.0235 [0.0220, 0.0250] | 0.0347 [0.0307, 0.0390] | n/a | n/a |

Footnote, not clean: `xgboost_ultimate` with v0's val-selected settings (65/35 CatBoost/PCA on Marin,
nanochat alpha 0.49) on the same heads: Marin 0.0289 [0.0273, 0.0306], nanochat
0.1783 [0.1665, 0.1900], macro 0.0797.

**The two train-only protocols disagree on Marin.** The size split (130M -> 300M) prefers pure PCA; grouped CV
prefers 75% CatBoost, close to v0's val-tuned 65%. On val the CV choice is much better on Marin (paired difference
0.0147 [0.0135, 0.0159] Curve MAE over the NCPL families). Picking the protocol by this val result would be val
selection again, so we report both; the hidden test will tell which transfers.

## NCPL Table-1 columns (final loss vs NCPL's own final labels, NCPL's OOD val)

| method | NCPL mode | Marin MAE | Marin RMSE | Marin rho | StepLaw MAE | StepLaw RMSE | StepLaw rho |
|---|---|---|---|---|---|---|---|
| NCPL paper Table 1 (ft 1.7B) | paper | 0.0168 | 0.0239 | 0.9299 | 0.0223 | 0.0345 | 0.9837 |
| NCPL-final (released) | final-loss query | 0.0189 | 0.0290 | 0.9473 | 0.0204 | 0.0287 | 0.9893 |
| NCPL-intermediate (released) | final-loss query | 0.0130 | 0.0204 | 0.9256 | 0.0216 | 0.0358 | 0.9851 |
| `chinchilla` (train-only) | | 0.3523 | 0.3541 | 0.7969 | 0.5067 | 0.5176 | 0.9044 |
| `chinchilla_refit` (train-only) | | 0.3576 | 0.3598 | 0.7937 | 0.4165 | 0.4216 | 0.8478 |
| `xgboost` (train-only) | | 0.0729 | 0.0920 | 0.8246 | 0.0378 | 0.0480 | 0.9786 |
| `xgboost_v2` (train-only) | | 0.0648 | 0.0920 | 0.8642 | 0.0338 | 0.0471 | 0.9614 |
| `xgboost_ensemble` (train-only) | | 0.0713 | 0.0902 | 0.5833 | 0.0305 | 0.0405 | 0.9869 |
| `two_stage` (train-only) | | 0.1167 | 0.1296 | 0.8379 | 0.0382 | 0.0468 | 0.9753 |
| `pca_xgboost` (train-only) | | 0.0283 | 0.0436 | 0.8058 | 0.0883 | 0.0964 | 0.9639 |
| `xgboost_ultimate` (train-only, size split) | | 0.0264 | 0.0379 | 0.8891 | 0.0169 | 0.0277 | 0.9880 |
| `xgboost_ultimate_kfold` (train-only, 5-fold CV) | | 0.0183 | 0.0312 | 0.8602 | 0.0169 | 0.0277 | 0.9880 |
| `mlp` (train-only) | | 0.1133 | 0.2227 | 0.7562 | 0.0770 | 0.1165 | 0.8212 |
| *`xgboost_ultimate`, v0: val-selected blend, old Marin configs (footnote)* | | *0.0157* | *0.0228* | *0.925* | *0.0169* | *0.0278* | *0.988* |

NCPL details, provenance, and the open question whether the released weights were selected on this val split:
[`baselines/ncpl/README.md`](ncpl/README.md).

## Paired comparisons (NCPL families, A - B, 95% CI; NCPL rows use curve queries, also for Final MAE / rho)

| A - B | Curve MAE | Final MAE | Final rho |
|---|---|---|---|
| NCPL-intermediate - xgboost_ultimate | -0.0151 [-0.0168, -0.0134] (A better) | -0.0021 [-0.0034, -0.0008] (A better) | -0.0341 [-0.0542, -0.0160] (B better) |
| NCPL-intermediate - xgboost_ultimate_kfold | -0.0004 [-0.0016, +0.0009] (not distinguishable) | +0.0021 [+0.0010, +0.0034] (B better) | -0.0196 [-0.0381, -0.0004] (B better) |
| NCPL-intermediate - xgboost_ultimate_v0settings | -0.0013 [-0.0026, +0.0000] (not distinguishable) | +0.0029 [+0.0017, +0.0041] (B better) | -0.0265 [-0.0439, -0.0102] (B better) |
| xgboost_ultimate_v0settings - xgboost_ultimate | -0.0138 [-0.0149, -0.0128] (A better) | -0.0050 [-0.0060, -0.0040] (A better) | -0.0076 [-0.0201, +0.0044] (not distinguishable) |
| xgboost_ultimate_kfold - xgboost_ultimate | -0.0147 [-0.0159, -0.0135] (A better) | -0.0042 [-0.0053, -0.0032] (A better) | -0.0145 [-0.0311, +0.0005] (not distinguishable) |
| NCPL-intermediate - xgboost | -0.0306 [-0.0327, -0.0286] (A better) | -0.0355 [-0.0382, -0.0328] (A better) | +0.0028 [-0.0220, +0.0267] (not distinguishable) |

Reading: against the size-split choice NCPL is better on Curve MAE; against the CV choice (and the val-tuned v0
settings) Curve MAE is not distinguishable and the GBT is better on final MAE and rho. On val, "NCPL vs the best
GBT" therefore depends on a selection protocol choice; the hidden test decides.

**Config-identical spread.** Val has 224 pairs of Marin runs with byte-identical config.json and different
curves (sweep runs whose recipes differ in fields the schema does not record, or reruns): mean |y1-y2|/2 = 0.0153
over the last 90%, 0.0063 at the final step. No config-only predictor can do better than that on those runs.

Reproduce: `python scripts/retrain_baselines.py --out OUT --ncpl-processed <NCPL repo>/processed_data` (CPU, ~15 min
on 12 cores; run it on a compute node), then `python scripts/score_v1.py -p OUT/<method>/val_preds.json.gz --split val`
(gunzip first). NCPL: `baselines/ncpl/predict_ncpl.py` (GPU). The 5-fold CV row:
`python scripts/retrain_ultimate_kfold.py --out OUT` (CPU, ~4 min on 12 cores).

## `chinchilla`

**File:** [`losscast_bench/baselines/chinchilla.py`](../losscast_bench/baselines/chinchilla.py)

Implements the Hoffmann et al. scaling law `L(N, D) = E + A/N^α + B/D^β` with
the published coefficients. For the full curve, `D` is interpolated as
`step/total_steps × tokens_total`. Loss at step 0 is set to `log(vocab_size)`
since the functional form is undefined at zero tokens.

**Reproduce:**
```bash
python scripts/run_baseline.py --split val --method chinchilla \
    --output baselines/chinchilla_predictions.json
losscast-eval --split val -p baselines/chinchilla_predictions.json
```

## `chinchilla_refit`

**File:** [`losscast_bench/baselines/chinchilla_refit.py`](../losscast_bench/baselines/chinchilla_refit.py)

Same functional form as `chinchilla`, but the five coefficients
(E, A, B, α, β) are refit to the benchmark's own train split via bounded
least-squares (`scipy.optimize.least_squares`, TRF method). Bounds keep α, β ∈
[0.05, 1.5] and E ∈ [0, min(L) − 0.05] so the fit stays in the regime of
interpretable scaling-law coefficients rather than degenerating into two large
cancelling terms (which is what an unconstrained fit produces when the
training distribution mixes two loss regimes, as ours does).

Our fit on the 3,977-run train split:
```
  E=0.0000  A=170.66  B=17.31  α=0.2608  β=0.1036
```

The α close to Hoffmann's 0.34 suggests a real signal; the low β and E=0 floor
reflect that a single Chinchilla form struggles to straddle Marin (C4 eval
loss, irreducible floor ~2.0) and StepLaw (smoothed pretraining loss,
irreducible floor ~2.5) simultaneously. A per-source refit would close more of
the remaining gap — see the NCPL paper for numbers.

**Reproduce:**
```bash
pip install -e '.[xgboost]'   # pulls numpy + scipy
python scripts/train_chinchilla_refit.py
```

## `xgboost`

**File:** [`losscast_bench/baselines/xgboost_baseline.py`](../losscast_bench/baselines/xgboost_baseline.py)

Gradient boosted trees over flattened config features. One training row per
`(run, eval_step)` pair — `step` is an input feature, so a single model
predicts the whole curve by varying it.

### Features (45 total)

Numeric features extracted from `RunConfig`:

- **Model:** `n_layers`, `d_model`, `n_heads`, `head_dim`, `d_ff`, `d_ff_ratio`,
  `vocab_size`, `n_kv_heads`, `gqa_ratio`, `log_n_params`, `tied_embeddings`,
  `rope`
- **Optimizer:** `log_lr`, `weight_decay`, `beta1`, `beta2`, `log_eps`,
  `grad_clip`, `has_grad_clip`, `mup`
- **Schedule:** `log_warmup_steps`, `log_total_steps`, `warmup_ratio`,
  `cooldown_ratio`, `final_lr_ratio`
- **Data:** `seq_len`, `log_batch_tokens`, `log_tokens_total`,
  `log_tokens_per_param`
- **Hardware / parallelism:** `dp_size`, `tp_size`, `log_eval_interval`

Step-varying features computed per (config, step):

- `step`, `step_frac`, `log_step`, `log_tokens_seen`, `is_init`,
  **`chinchilla_pred`** — the Chinchilla baseline prediction at this step.
  Including it lets XGBoost effectively learn the residual over scaling laws,
  which is easier than predicting loss directly (same trick NCPL uses).

Label-encoded categorical features: `optimizer_name`, `activation`,
`norm_type`, `lr_schedule`, `eval_dataset`, `tokenizer`, `arch`.

### Hyperparameters

```
n_estimators      = 600
max_depth         = 8
learning_rate     = 0.05
subsample         = 0.9
colsample_bytree  = 0.9
min_child_weight  = 5
objective         = reg:squarederror
tree_method       = hist
```

v1: chosen from a 4-point grid on the internal train split (selected: 600 trees, depth 10).

### Reproduce

```bash
pip install -e '.[xgboost]'
python scripts/train_xgboost.py
```

Output (abridged):
```
   xgb train  huber=0.000090  R²=0.9960  MAPE=0.38%  final_huber=0.000037
     xgb val  huber=0.000502  R²=0.9605  MAPE=1.76%  final_huber=0.000369
  chin train  huber=0.003474  R²=0.7893  MAPE=12.15%  final_huber=0.003454
    chin val  huber=0.003721  R²=0.6967  MAPE=13.58%  final_huber=0.003802
```

The 5.6× train→val gap on XGBoost (huber 0.000090 → 0.000502) reflects the
genuine OOD difficulty. Chinchilla unsurprisingly looks similar on train and
val since it doesn't fit the data at all.

Saves the fitted model to `baselines/xgboost.pkl` and val predictions to
`baselines/xgboost_predictions.json`. `scripts/run_baseline.py --method xgboost`
can reuse the saved model for other splits.

## `xgboost_ultimate`

**File:** [`losscast_bench/baselines/xgboost_ultimate.py`](../losscast_bench/baselines/xgboost_ultimate.py)

Per-source hybrid that routes each run to a source-specific head:

| Source | Head | Rationale |
|---|---|---|
| Marin | v0: 65% global CatBoost + 35% Marin-only PCA-XGBoost (val-selected); v1 train-only: 100% PCA-XGBoost | Marin spans 11 optimizer families whose effects don't decompose linearly; CatBoost's native string-categorical handling beats label-encoded XGBoost. Blending with Marin-only PCA dropped MAE from 0.0229 to **0.0157** and lifted ρ from 0.9113 to 0.9246 — the two heads make complementary errors. Training the CatBoost on *all* train rows (245k) rather than Marin-only (37k) matters: Marin-only fit gives 0.118 MAE, all-train gives 0.023 (before blending), because cross-source rows teach generic N/D scaling. |
| StepLaw | 100% per-source PCA-XGBoost (K=16 resample, 8 PCs) | StepLaw is essentially AdamW with dense LR/batch-size sweeps, so curves live on a very low-rank manifold. Fitting PCA on StepLaw only captures the sweep structure cleanly. Mixing in global CatBoost here hurts, because CatBoost is bad on StepLaw (global MAE 0.164). |

**v0 (val-selected, old Marin configs; kept for the record).** The Marin blend weight was picked on val by a 5%-granularity sweep
(`losscast-dev/v0-val-tuning/_sweep_marin.py` pass 1); the v1 train-only protocol picks w_cat = 0 instead (internal-split Curve MAE
0.0599 at w_cat 0 vs 0.0758 at 0.65):

  | w_cat | Marin MAE | Marin ρ |
  |---|---|---|
  | 0.55 | 0.0158 | 0.9230 |
  | **0.60** | **0.0157** | 0.9238 |
  | **0.65** | **0.0157** | **0.9246** |
  | 0.70 | 0.0160 | 0.9238 |
  | 1.00 (pure CatBoost) | 0.0229 | 0.9113 |
  | 0.00 (pure PCA) | 0.0340 | 0.8818 |

### Feature-engineering ablation (v0, on val; all dropped)

`losscast-dev/v0-val-tuning/_ablate_features.py` (v0, evaluated on val) tested seven hand-crafted feature groups on
top of the current CatBoost head (blended with Marin PCA at w_cat=0.65).
Every group hurt — either MAE, ρ, or both — and none gave a meaningful
improvement on both metrics.

| Added group | Marin MAE | Marin ρ | Δ MAE | Δ ρ |
|---|---|---|---|---|
| baseline (no extras) | 0.0157 | 0.9246 | — | — |
| + effective-compute (FLOPs, flops/GPU, tokens/GPU) | 0.0259 | 0.9036 | +0.0102 | −0.0210 |
| + architecture ratios (params/layer, attn/FFN, GQA, emb fraction) | 0.0205 | 0.9068 | +0.0047 | −0.0178 |
| + optimizer×arch interactions (lr/log(N), wd/lr, batch/N) | 0.0233 | 0.8991 | +0.0076 | −0.0255 |
| + schedule shape (warmup/stable/cooldown fractions, LR integral) | 0.0198 | 0.8721 | +0.0040 | −0.0525 |
| + scaling-law features (log(chin), chin², chin-gap) | **0.0151** | 0.9069 | −0.0006 | −0.0176 |
| + dataset flags (is_fineweb, is_c4, ...) | 0.0324 | 0.9212 | +0.0166 | −0.0034 |

Only `+scaling_residual` improved MAE, by 0.4% — but cost 1.8pp of ρ. Since
ρ is the metric where we still trail NCPL, that trade is not worth taking.

**Takeaway:** with 2,134 Marin train runs and a 430M→1.2B scale
extrapolation, parsimony beats elaboration. More features widen the
ID→OOD generalization gap faster than they improve in-distribution fit.
`xgboost_ultimate` therefore keeps the lean v2 feature set plus the
blend, unchanged.

### Ablation summary (v0, all numbers on val, old Marin configs)

Tried on top of `xgboost_v2` / `pca_xgboost` baselines. Only CatBoost and
per-source PCA made the final model.

| Variant | Marin MAE | Marin ρ | StepLaw MAE | StepLaw ρ | Decision |
|---|---|---|---|---|---|
| LightGBM (drop-in for XGBoost) | 0.0522 | 0.526 | 0.0290 | 0.986 | dropped — slight regression |
| CatBoost (global) | **0.0235** | **0.910** | 0.1642 | 0.830 | kept for Marin head |
| Residual-on-chinchilla-refit XGBoost | 0.0887 | 0.830 | 0.0538 | 0.948 | dropped — miscalibrated residuals |
| Target-encoded optimizer name | 0.0444 | 0.508 | 0.0304 | 0.987 | dropped — loses label info trees use |
| Per-source PCA-XGBoost | 0.0340 | 0.882 | **0.0169** | **0.988** | kept for StepLaw head |
| Uniform blend (v2 + pca + chinchilla_refit) | 0.1441 | 0.703 | 0.0748 | 0.977 | dropped — chinchilla_refit poisons the average |

### Reproduce

```bash
pip install -e '.[xgboost]' && pip install catboost
python scripts/train_xgboost_ultimate.py --verbose
```

Fit takes ~3 minutes on CPU, writes `baselines/xgboost_ultimate/` as a
directory of pickles (CatBoost model + PCA basis + XGBoost coefficient
heads + blend meta).

### Known limitations

- **In-distribution only.** The categorical encoder label-encodes at fit time;
  unseen optimizers / tokenizers / schedules fall back to `-1`, which trees
  treat as a numerical extrapolation and is unlikely to generalize well.
- **Ignores the code layer.** `model.py` / `optimizer.py` are not read — only
  the structured JSON. An agent-based predictor that consumes the source code
  could recover details the schema doesn't capture (per-layer init scaling,
  custom attention patterns, etc.).
- **Ignores mid-curve dynamics.** Each (run, step) row is scored independently,
  so warmup kinks and schedule-induced wiggles are modelled only through the
  step features. A sequence model over the whole curve could do better.
