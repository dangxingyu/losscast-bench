# Building a loss predictor for LossCast-Bench

This guide is for an agent or a person who wants to build a predictor, measure it honestly on the public data,
and submit it to the hidden test. The rules referenced here are in [spec/EVAL_SPEC.md](spec/EVAL_SPEC.md); the LLM
tiers are in [spec/LLM_TRACK.md](spec/LLM_TRACK.md).

## 1. Install

```bash
git clone https://github.com/dangxingyu/losscast-bench.git
cd losscast-bench
pip install -e ".[xgboost]"
```

## 2. The task

A predictor is a function from one run's recipe to its loss curve:

- input: `config.json` (model, optimizer, data, schedule, eval steps) and, when present, `model.py` and
  `optimizer.py` as text;
- output: a loss value (nats) for **every** eval step of the run.

```python
from losscast_bench.data import load_split

configs, truths = load_split("train")
c = configs[0]
print(c.run_id, c.model.n_layers, c.model.d_model, c.optimizer.name, c.optimizer.lr)
print(c.eval_steps[:5], "...", c.eval_steps[-1])
```

Loss levels depend on the tokenizer and the eval set, so a predictor must use `data.tokenizer` and
`data.eval_dataset`: Marin runs report C4-en eval loss with the Llama-3 tokenizer, StepLaw and nanochat runs
report training loss on their own corpora.

## 3. Use the splits the way the leaderboard does

| Split | Use it for | Do not |
|---|---|---|
| `train` | fitting and all model selection for numbers you call clean | |
| `val` | tuning, debugging, sanity checks | call a val-selected val number clean |
| hidden `test` | the leaderboard | (you never see it) |

`val` is a pure scale extrapolation for the NCPL part (train <= 430M params, val > 430M) and a depth
extrapolation for nanochat (train d8/d12, val d18/d24). To get a clean val number, make every choice on an
internal split of `train` that mimics this shift, for example fit on runs <= 300M params and select on
300M-430M runs, then report val once. Write `val-selected` next to any val number that used val for a choice.
For the test submission you may fit on `train` and `val`.

## 4. Score locally with the v1 metrics

```bash
# predictions.json: {"runs": [{"run_id": ..., "predictions": {"<step>": loss, ...}}, ...]}
losscast-score -p predictions.json --split val                      # v1 metrics per source, with 95% CIs
losscast-score -p predictions.json --split val -o results.json      # also write JSON
losscast-score -p mine.json --compare other.json --split val        # paired bootstrap, mine - other
losscast-score -p preds.json --split val --families ncpl_marin,ncpl_steplaw   # score a subset of sources
```
(`losscast-score` is `scripts/score_v1.py`; the v0 command `losscast-eval` still prints the legacy pooled metrics.)

The grid to predict is `config.eval_steps`. For public runs loaded with `load_split`, it is the logged grid
(the keys of `losses.json`); on the hidden test it is the `eval_steps` list in each request.

The v1 metrics (EVAL_SPEC section 3), per run and then averaged with equal weight per run within each source:

| Metric | Definition |
|---|---|
| Curve MAE (primary) | mean \|prediction - truth\| over checkpoints in the last 90% of training |
| Final MAE / RMSE | error at the last checkpoint |
| Final rho | Spearman correlation of predicted vs true final loss within a source / family |
| Huber (delta = 0.01) | as v0, over the last 90%; kept for continuity |
| Floor | on 2-seed data: mean \|seed1 - seed2\| / 2, the error of a perfect predictor |

Scoring is fail-closed: a prediction file that misses any run or any eval step, or has a non-finite or
non-positive value, is not scored. To compare two predictors, use the paired bootstrap in the scorer
and write "better" only when the paired 95% interval excludes zero.

## 5. Baselines to start from

`losscast_bench/baselines/` has Chinchilla (fixed and refit), gradient-boosted trees on config features, PCA on
log-residual curves plus trees, a two-stage model and an MLP. [baselines/README.md](baselines/README.md) has
their v1 val numbers with train-only selection, our run of NCPL's released checkpoint, and the v0 numbers
(labeled val-selected).

```python
from losscast_bench.baselines.chinchilla import predict_batch
from losscast_bench.data import load_split
from losscast_bench.schema import save_predictions

val_configs, _ = load_split("val")
save_predictions(predict_batch(val_configs), "chinchilla_val.json")
```

## 6. Submit to the hidden test

The hidden test contains configs whose curves were never published, trained by us with two seeds each. You
submit code; the eval server runs it.

A submission is a directory:
```
my_predictor/
  predict.py          python predict.py --requests requests.jsonl --public-data DIR --out predictions.json
  requirements.txt    pinned versions (or a container image digest)
  submission.json     name, authors, track (model | T0 | T1 | T2), data used for fitting,
                      whether val was used for selection; for LLM tracks the model id
  ...                 fitted weights, etc.
```
Each line of `requests.jsonl` is one hidden config:
```json
{"request_id": "q_7f3a...", "family": "A-MARIN", "config": {"model": {...}, "optimizer": {...}, "data": {...},
 "schedule": {...}}, "files": {"model.py": "...", "optimizer.py": "..."}, "eval_steps": [0, 1000, ...]}
```
Write `predictions.json` keyed by `request_id`. The server runs `predict.py` with no network, 4 CPU cores,
16 GB of memory and 2 CPU-hours in total, then releases family-level metrics with confidence intervals and the
seed floor. Per-config errors are never released. One test evaluation per submitter per 7 days; every
evaluation is listed.

## 7. LLM-agent predictors

If your predictor is an LLM agent, submit it to the LLM-predictor track instead: T0 (read and reason only),
T1 (plus Python in a CPU sandbox; no training of the target model or any proxy), or T2 (plus a metered budget of
pilot runs). Each tier is ranked separately with tokens and wall time per prediction. See
[spec/LLM_TRACK.md](spec/LLM_TRACK.md).

## 8. What tends to matter

- Curves on the NCPL part are smooth and low-rank: a few principal components of the log-loss residual
  describe most of the shape, and the level is set by size, tokens, learning rate and optimizer.
- The code layer carries information the JSON does not (initialization scaling, attention variants, optimizer
  details); no baseline uses it yet.
- Hidden families include optimizers, schedules and architectures that are absent from `train`; a predictor that
  memorizes per-optimizer offsets will not transfer.
