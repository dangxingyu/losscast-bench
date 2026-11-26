# Design notes

This file records why LossCast-Bench is built the way it is, so that contributors (people or agents) can make
consistent decisions when the schema or the scope changes. The normative rules are in `spec/`.

## The problem

Scaling laws model loss as a function of parameter count N and token count D. Real outcomes also depend on the
optimizer and its hyper-parameters, the schedule, the architecture details, the initialization and the data
mix. LossCast-Bench treats the whole recipe as the input: given a fully specified run, predict its loss curve.

We ask for the full curve, not only the final loss, because the curve carries the training dynamics (warmup,
instabilities, the cooldown drop), because a curve predictor can answer "when should I stop" and "how much more
compute helps", and because it separates methods that agree on the final loss.

## Two layers of input

Each run has a JSON layer (`config.json`) and a code layer (`model.py`, `optimizer.py`). The JSON layer is
what tabular predictors use. It cannot carry everything: per-layer init scales, attention variants, optimizer
implementation details. The code layer keeps those, for predictors that read code, which is what the LLM track
measures.

## What is measured: `eval_dataset` and `tokenizer`

Losses are comparable only between runs with the same tokenizer and eval set. Marin runs report eval loss on
C4-en (Paloma) with the Llama-3 tokenizer; StepLaw runs report pretraining loss on StepLaw's corpus; the
nanochat runs report training loss with an 8k BPE tokenizer. `eval_dataset` and `tokenizer` are required fields
so predictors can learn that these live on different scales. In the v1 data fleet, every family has one
tokenizer and a fixed held-out eval set evaluated in full at fixed token intervals, and the training loss is kept
as a secondary series.

## Splits, and why val is not a leaderboard

v0 used the public validation split to choose models and blend weights and then reported results on the same
split, including a comparison with NCPL. That comparison was not clean. v1 separates the roles:

- `train` is for fitting and for every choice behind a number that is called clean;
- `val` is public and is for tuning; numbers on it are reported with that label;
- the hidden `test` is the only place where leaderboard claims are made.

The NCPL part of train/val keeps NCPL's out-of-distribution rule (train <= 430M params, val > 430M), so v0, v1
and NCPL numbers on val remain comparable.

## The hidden test

The test is hidden because its data are private: curves of runs that we train and never publish. Public data
(Marin, StepLaw, NCPL) cannot be test data, since anyone can download it, and frontier LLMs may have seen it.

The test is organized in families. A family is one pipeline (code, data, tokenizer, eval set) and one recipe
space. Each family has public calibration runs from the same pipeline, so a predictor can learn the family's
loss level, and hidden runs beyond the calibration runs along one axis: scale for Part A (the NCPL-matched Marin
and StepLaw families above 430M params), and a new optimizer, schedule, architecture, size or training length
for Part B. Asking a predictor to guess the loss level of an unseen pipeline from nothing would measure luck.

## Seeds and the noise floor

Two runs that differ only in seed end at different losses. A predictor that never sees the seed cannot do better
than predict their mean, so the seed spread is the floor of any metric. Every hidden config is trained with two
seeds; the target is the seed mean, and the floor is the mean of |seed 1 - seed 2| / 2, which for independent
Gaussian seed noise has the same distribution as the error of a perfect predictor. Printing the floor next to
every number tells the reader how much of an error is left to remove.

## Weighting

v0 pooled all (run, step) points, so a StepLaw run with about 90 checkpoints weighed almost four times as much as
a Marin run with about 24, and StepLaw dominated the score. v1 averages within a run first, then over configs
within a family, then over families with equal weight. The first 10% of training is excluded from the primary
metric, because the initial drop is large, noisy and nearly the same for every recipe; it is reported as a
diagnostic.

## Why an LLM-predictor track with tiers

A frontier LLM agent can read the recipe, the code and the public curves and predict a new curve. To be useful as
a measurement this needs boundaries that the harness enforces: T0 reads and reasons only; T1 may also run Python
on a CPU sandbox to fit the public data, but may not run or train the target model or any proxy of it, because
then the prediction comes from a simulation and not from the agent; T2 may spend a metered budget of small pilot
runs, which is the use case where a world model saves compute. Each tier reports tokens and wall time per
prediction, since cost is part of the answer.

## The data fleet

The long-term goal needs much more and cleaner data than the published sweeps. The fleet packs many short runs
onto idle TPUs and GPUs, tolerates preemption, and records every run the same way: complete config, the code
that ran and its commit, one tokenizer and fixed eval sets per family, eval at fixed token intervals, repeated
seeds, and a space-filling (Sobol) design over size, shape, learning rate, weight decay, batch, warmup and
schedule, optimizer, sequence length and data mix. Public runs go to `data/train`; hidden runs go only to private
storage.

## Relationship to NCPL

NCPL (Zhang, Wen, Ma 2026, arXiv 2602.10300) fine-tunes Qwen3-1.7B to predict loss from a text description of the
configuration, as a residual over a Chinchilla fit, on Marin and StepLaw sweeps. Our NCPL-derived data is their
published dataset converted to our schema (Marin as C4-en eval loss, StepLaw as pretraining loss, StepLaw shapes
parsed from run names, epsilon decoded from -log10). Differences: we predict raw loss curves, we keep a code
layer, we label the loss type, and the benchmark is meant to keep growing. In v1 we run NCPL's released
checkpoint ourselves on val and on the hidden test, so the comparison uses the same configs and the same scorer.

## Open schema questions

- Loss smoothing: StepLaw's published curves and NCPL's training targets may differ in smoothing; a
  `loss_smoothing` field is likely needed.
- Multiple eval sets: fleet runs keep several eval series in `evals.json`; the primary series is `losses.json`.
- Data mixtures: `data.mix` is free-form; a structured mixture format is needed once fleet families vary it.
