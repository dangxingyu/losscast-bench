# LossCast-Bench

LossCast-Bench asks a predictor to read a complete pretraining recipe (architecture, optimizer, data, schedule,
given as JSON plus optional source code) and predict the evaluation loss at every checkpoint of the run, before
the run exists. The long-term aim is a world model of deep learning: a predictor good enough that a researcher
can ask it what a run will do instead of running it.

[Project page](https://dangxingyu.github.io/losscast-bench/) ·
[Evaluation spec](spec/EVAL_SPEC.md) ·
[LLM-predictor track](spec/LLM_TRACK.md) ·
[Data fleet standard](spec/DATA_FLEET.md) ·
[Data format](docs/data.md) ·
[Build a predictor](PREDICT.md) ·
[Contribute runs](CONTRIBUTE.md)

## Status (v1, November 2026)

v1 replaces the v0 evaluation, which had three problems: the public validation split was used to choose models
and blend weights, so the v0 comparison with NCPL was not clean; the hidden test was 26 runs of one recipe
family; and there was no eval server. v1 changes:

| Part | v1 | State |
|---|---|---|
| Hidden test | New runs that we train and never publish, two seeds per config. Part A matches NCPL's out-of-distribution regime (Marin and StepLaw recipe families, > 430M params); Part B is out of distribution (new optimizers, schedules, architectures, larger scale, longer training). | not frozen: 2 hidden runs finished on the first night, no config with both seeds yet |
| Metric | Curve MAE in nats over the last 90% of each run, each config weighted equally, averaged per family; final-loss MAE / RMSE / Spearman rho per family for NCPL comparability; the seed-noise floor next to every number. | specified |
| Model selection | Validation is for tuning. A number is called clean only if every choice was made on `train`. Leaderboard claims are made on the hidden test only. | baselines being retrained |
| NCPL | Its released checkpoint is run by us on val and on the hidden test, as a baseline. | run on val (below); request path ready for test |
| LLM-predictor track | Frontier LLM agents predict curves from config + code + public data, in three tiers: T0 reasoning only, T1 sandboxed CPU numerics, T2 a metered GPU pilot budget. | runner, enforcement and a 20-run val pilot done (below); T2 designed |
| Data fleet | Many short runs on idle TPUs and GPUs, one tokenizer and fixed eval sets per family, eval at fixed token intervals, complete config and code, repeated seeds, Sobol designs. | first 16 public runs in `data/train` |

Numbers from v0 that used the validation split for selection are kept only in [baselines/README.md](baselines/README.md)
and are labeled `val-selected (v0)`.

## The task

Input: a `RunConfig` (JSON) and, where the run has them, `model.py` and `optimizer.py` (the nanochat runs and the
new fleet runs do; the 5,086 runs converted from NCPL's logs have no code files).
Output: the loss at every eval step of the run.

```json
{"run_id": "ncpl_marin_sweep-1.2b-48B-muon...", "predictions": {"0": 10.9, "1000": 3.71, "2000": 3.45, "46079": 2.83}}
```

A run directory looks like this:
```
data/train/<run_id>/
  config.json     recipe (model, optimizer, data, schedule, eval interval)
  losses.json     ground-truth loss at every eval step (nats)
  model.py        self-contained PyTorch model (optional)
  optimizer.py    only for non-standard optimizers (optional)
```
Full format: [docs/data.md](docs/data.md).

## Public data

| Source | Train | Val | Params | Optimizers | Loss |
|---|---:|---:|---|---|---|
| Marin optimizer sweeps (via NCPL) | 2,134 | 415 | 130M-1.2B | 11 (AdamW, NAdamW, Muon, SOAP, Kron, Cautious, Lion, Mars, Scion, ...) | eval loss on C4-en (Paloma), Llama-3 tokenizer |
| StepLaw (via NCPL) | 1,843 | 694 | 72M-908M | AdamW (lr x batch sweeps) | pretraining loss |
| nanochat / autoresearch | 590 | 220 | d8-d24 | Muon + AdamW | training loss from the run log, 8k BPE tokenizer |
| v1 fleet: StepLaw-style (GPU) | 12 | 0 | 124M-200M | AdamW lr x batch (Sobol) | eval loss on held-out DCLM, GPT-NeoX tokenizer |
| v1 fleet: Marin recipe on Nemotron-CC (TPU) | 4 | 0 | 130M | AdamW, Muon | C4-en eval loss (Paloma), Llama-3 tokenizer |
| **Total** | **4,583** | **1,329** | | | |

The NCPL part keeps NCPL's out-of-distribution split exactly: train has runs <= 430M parameters, val has the
1,109 runs > 430M. Every val prediction on that part is a scale extrapolation. Nanochat adds d8/d12 runs to train
and d18/d24 runs to val.

Known caveats: the StepLaw and nanochat curves are training loss on each source's own corpus and tokenizer, so
their level is not comparable with Marin's C4-en eval loss (the `eval_dataset` and `tokenizer` fields say so); Marin, StepLaw and NCPL data are
public, so an LLM may have seen them in pretraining, which is one more reason claims are made on the hidden test.
The v0 conversion of the Marin runs had wrong sequence length, token counts, tokenizer, vocabulary and FFN width;
these are fixed in v1 (see [docs/data.md](docs/data.md#known-data-issues)).

## Evaluation (v1)

The full protocol is in [spec/EVAL_SPEC.md](spec/EVAL_SPEC.md). In short:

- **Families.** Every test run belongs to a family (one pipeline: code, data, tokenizer, eval set). Each family
  also has public calibration runs from the same pipeline, so predictors can learn its loss level; the hidden runs
  lie beyond them along the family's test axis (larger scale for Part A, a new optimizer, schedule or architecture
  for Part B).
- **Target and floor.** Each hidden config is trained with two seeds. The target is the seed-mean curve. The floor
  is the mean of |seed 1 - seed 2| / 2, which estimates the error of a perfect predictor; it is printed next to
  every metric.
- **Metrics.** Per config: mean absolute error over the checkpoints in the last 90% of training (curve MAE) and
  at the final checkpoint (final MAE). Per family: the mean over configs, so a run with many checkpoints does not
  count more than one with few; also final RMSE and Spearman rho. The overall score is the mean over families.
- **Claims.** Two predictors are compared with a paired bootstrap over configs. "Better" is written only if the
  paired 95% interval excludes zero.
- **Submissions.** A predictor is code (`predict.py`). The eval server runs it in a sandbox with no network on
  hidden configs (config and code files only, opaque ids) and releases only family-level aggregates.

## Tracks

| Track | What the predictor may do |
|---|---|
| Model | any code trained on public data; CPU-capped at evaluation |
| LLM T0 | an LLM agent reads files and writes predictions; no code execution |
| LLM T1 | T0 plus Python in a CPU sandbox (no network, no GPU, CPU and memory caps); may fit models to public data; may not run or train the target model or any proxy of it |
| LLM T2 | T1 plus a metered budget of small pilot training runs through the harness (0.3%, 1%, 3% of the target's FLOPs) |

Each LLM tier is ranked separately and reports tokens and wall time per prediction. The exact boundaries and how
the harness enforces them are in [spec/LLM_TRACK.md](spec/LLM_TRACK.md).

## Results on val (public, tuning split)

These are validation numbers, reported for orientation; they are not leaderboard claims. All our baselines were
retrained with every choice made on an internal split of `train`; NCPL's two released checkpoints were run by us
with the authors' code. Final-loss MAE (nats) against NCPL's own final-loss labels, on NCPL's 1,109
out-of-distribution val runs (> 430M params), as in NCPL's Table 1:

| Predictor | Selection | Marin MAE (415) | StepLaw MAE (694) |
|---|---|---:|---:|
| NCPL ft-1.7B, paper Table 1 | as published | 0.0168 | 0.0223 |
| NCPL-final, released checkpoint (our run) | as released | 0.0189 | 0.0204 |
| NCPL-intermediate, released checkpoint (our run) | as released | 0.0130 | 0.0216 |
| `xgboost_ultimate` | train-only, size split (pre-registered) | 0.0264 | 0.0169 |
| `xgboost_ultimate` | train-only, grouped 5-fold CV | 0.0183 | 0.0169 |
| `pca_xgboost` | train-only | 0.0283 | 0.0883 |
| `xgboost_v2` | train-only | 0.0648 | 0.0338 |
| `xgboost_ultimate`, v0 blend | val-selected (v0, old data) | 0.0157 | 0.0169 |

Paired bootstrap over runs on curve MAE (NCPL-intermediate minus `xgboost_ultimate`): on Marin NCPL is better under
both selection protocols (-0.0330 [-0.0357, -0.0302] with the size split, -0.0037 [-0.0051, -0.0021] with 5-fold
CV); on StepLaw the tree model is better (+0.0028 [+0.0009, +0.0048]); averaged over the two sources they are tied
under CV (-0.0004 [-0.0016, +0.0009]). The v0 statement that `xgboost_ultimate` beats NCPL on both sources is
withdrawn: neither train-only protocol supports it on Marin. Neither released NCPL checkpoint reproduces the paper's
Marin number within 10%, and which one the paper used (and whether it was chosen on this split) is not stated.

v1 curve MAE (last 90% of each run, each run weighted equally) for the same predictors and for nanochat is in
[baselines/README.md](baselines/README.md) and on the project page.

**LLM-track pilot (val, 20 runs).** Claude Opus 5.5 agents in sessions of 10 targets, two sessions per tier, with only
the training split visible: on the 15 Marin and StepLaw targets, T0 (read only, no code execution) reached curve MAE
0.0175 [0.013, 0.022], T1 (plus a CPU sandbox) 0.0242, NCPL-intermediate 0.0211 and train-only `xgboost_ultimate`
0.0503. T0 vs NCPL is not distinguishable (paired); both LLM tiers beat the tree model; NCPL is better on Marin and
T0 on StepLaw, where depth-only neighbours in train share the target's data order. A T0 prediction cost about
$0.26 at list price and 51 s. With the rest of val visible, both tiers drop below 0.01 by looking up dense-sweep
neighbours, which is why the track's comparisons use train-only bundles. Details: `docs/llm_track.md`.

## Quick start

```bash
git clone https://github.com/dangxingyu/losscast-bench.git
cd losscast-bench
pip install -e .

python -c "
from losscast_bench.data import load_split
from losscast_bench.baselines.chinchilla import predict_batch
from losscast_bench.schema import save_predictions
configs, _ = load_split('val')
save_predictions(predict_batch(configs), 'chinchilla_val.json')
"
losscast-score -p chinchilla_val.json --split val   # v1 metrics; macro curve MAE about 0.59
```

## Repository layout

```
spec/                 EVAL_SPEC.md, LLM_TRACK.md, DATA_FLEET.md (normative v1 specs)
losscast_bench/       schema, data loading, metrics and scorer, baselines, harness, LLM-track runner
scripts/              eval CLI, baseline training, validation, conversion
baselines/            baseline documentation and results
fleet/                data-fleet trainers (gpu/: PyTorch, tpu/: Levanter launch glue)
data/train, data/val  public runs (one directory per run)
docs/                 project page, data format, metrics
templates/            config / model / optimizer templates for contributors
losscast-dev/         conversion and split-building scripts used to build v0 data
tests/                unit tests (CPU only)
```

## Contributing

Runs are contributed as pull requests that add `data/train/<run_id>/`. See [CONTRIBUTE.md](CONTRIBUTE.md).
The most useful runs come with two seeds, a fixed held-out eval set, eval at fixed token intervals, and the exact
code that ran.

## Citation and license

If you use the NCPL-derived data, please also cite NCPL (Zhang, Wen, Ma 2026,
[arXiv 2602.10300](https://arxiv.org/abs/2602.10300)), Marin, and StepLaw. Code and data format: MIT.
