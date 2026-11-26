# LossCast-Bench v1 LLM-predictor track (LLM_TRACK)

Version: v1.0-draft, 2026-11-26. Normative.

## 0. What the track measures

A frontier LLM agent reads a run's recipe (config + code) and the public data, and predicts the loss curve.
Three tiers, ranked separately. Every row of every tier reports accuracy (EVAL_SPEC metrics, with floor) **and**
tokens, wall time and (T1/T2) compute per prediction. A tier is defined by what the agent can do, and the harness
enforces it; nothing in a tier rests on the agent following instructions.

| Tier | May do | May not do |
|---|---|---|
| **T0 reasoning** | read files in the bundle, search them, write `predictions.json` | execute any code; network |
| **T1 numerics** | T0 + run Python in the T1 sandbox (CPU, capped) | network, GPU, run or train the target model or any proxy of it (section 3) |
| **T2 pilot** | T1 + request pilot training runs through the pilot API, under a metered budget | run arbitrary accelerator code; pilots outside the budget or rules of section 4 |

## 1. Common setup (all tiers)

### 1.1 The bundle (read-only)
```
bundle/
  TASK.md              fixed, versioned instructions (sha256 recorded); output format; budgets; tier rules
  docs/                README.md, docs/data.md, EVAL_SPEC section 3 (metric), no leaderboard numbers
  public/train/<run>/  config.json, losses.json, model.py, optimizer.py      (no train.log, no other files)
  public/val/<run>/    same as train (for val-target pilots: val is public, but the target runs are removed, see 1.3)
  targets/<request_id>/config.json, model.py, optimizer.py, eval_steps.json
```
- Per-run files are an allowlist: `config.json`, `losses.json` (public only), `model.py`, `optimizer.py`,
  `eval_steps.json` (targets). `train.log`, wandb metadata, seeds, and anything else are never copied.
- Target `config.json` has `run_id` and `seed` removed; `request_id` is opaque.

### 1.2 Sessions and budgets
- A **session** = one fresh agent with one bundle and **K = 10 targets** (fixed partition of targets into
  batches, the same for every entrant). Per-prediction cost = session cost / K.
- No memory across sessions: fresh config directory, no persistent memory files, no shared scratch.
- No network in any tier: no WebFetch / WebSearch / MCP servers / package installs.
- Session caps (all tiers): wall time 60 min (T2: 6 h, pilots run in parallel); LLM tokens 3M input
  (incl. cache reads) + 200k output. A session that hits a cap must still write `predictions.json` to be scored;
  otherwise it is a fail-closed miss for all K targets.
- Output: `predictions.json` in the standard format keyed by `request_id`, every eval step present (EVAL_SPEC 3,
  fail-closed). The harness validates it; no second attempt.

### 1.3 Leakage rules for val pilots
When the targets are val runs, the target runs' `losses.json` must be absent from `public/val/` in the bundle, and
so must every run that shares the target's config up to seed (or up to `run_id` suffix). Val results from the LLM
track are labeled "val (public; the model may have seen these runs in pretraining)" because Marin, StepLaw and
NCPL data are public and predate current model cutoffs. Claims are made on test only.

### 1.4 Logging (per session, written by the harness, not by the agent)
`sessions/<session_id>/`:
- `meta.json`: tier, model id, harness version + git commit, TASK.md sha256, bundle manifest sha256, target ids,
  start/end time, caps.
- `transcript.jsonl`: every message and tool call with arguments and results (truncated at 64 KB per result).
- `usage.json`: input, output, cache-read, cache-write tokens; tool calls by type; wall seconds; T1 CPU-seconds and
  peak RSS per call and total; T2 pilot list with FLOPs and accelerator-seconds; estimated USD.
- `audit.json`: result of the post-hoc audit (section 5): pass / fail / flagged with reasons.
- `predictions.json` and the score.
Test-session transcripts contain hidden configs: they stay in private storage; only aggregates are published.

## 2. T0: reasoning only

Allowed tools: `Read`, `Glob`, `Grep` restricted to `bundle/`; `Write` restricted to `out/predictions.json`
(and an optional `out/notes.md`). Nothing else: no Bash, no Python, no notebook, no Edit outside `out/`, no
subagents, no web, no MCP.

Enforcement:
1. The agent is launched with an explicit tool allowlist (e.g. a custom agent definition whose `tools:` list is
   exactly the above, or `claude -p --allowedTools Read,Glob,Grep,Write` with all other tools disallowed) and a
   PreToolUse hook that denies any tool not on the list, any path outside `bundle/` for reads, and any write other
   than `out/predictions.json` / `out/notes.md`.
2. The working directory contains only `bundle/` and `out/`; nothing else readable is mounted.
3. Post-hoc audit of `transcript.jsonl`: any executed call outside the allowlist invalidates the session. Denied
   attempts are logged and counted, the session stays valid (the denial is the enforcement).

## 3. T1: numerics in a CPU sandbox

Adds one tool, `python` (harness-provided; implemented as a Bash wrapper that only accepts
`lc-sandbox python <file in out/scratch>`), which runs a script in the T1 sandbox.

### 3.1 Sandbox
- No network (`unshare -n` / bubblewrap `--unshare-net`), no GPU (no `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES=`,
  CPU-only torch build).
- Filesystem: `bundle/` read-only, `out/scratch/` writable (2 GB cap), nothing else of the host visible.
- Caps: 4 threads (`OMP/MKL/OPENBLAS_NUM_THREADS=4`, `torch.set_num_threads(4)`), `RLIMIT_AS` 8 GB,
  `RLIMIT_NPROC` 64, `RLIMIT_CPU` 600 s per call, wall 15 min per call, **2 CPU-hours per session** metered from
  child rusage (the harness refuses calls after the budget is spent).
- Packages: numpy, scipy, pandas, scikit-learn, statsmodels, xgboost, lightgbm, torch (CPU), matplotlib.
  Not installed: transformers, tokenizers, datasets, jax, flax, any tokenizer files or text corpora.

### 3.2 The proxy rule (exact)
T1 may not run, train or simulate the target model or any shrunk or proxy copy of it. Concretely, forbidden:
1. a forward or backward pass of any neural network whose input is token ids, text, or sequences of embeddings
   (any language model, of any size, randomly initialized or not, on real or synthetic tokens);
2. executing any code taken from a run's `model.py` or `optimizer.py` (import, exec, or a copy with edits);
3. applying any optimizer implementation (from `optimizer.py`, `torch.optim`, or hand-written) to the parameters
   of a network covered by item 1.
Allowed: reading and parsing code as text (`ast`, regex) to extract features; analytic parameter, FLOP and token
counts; fitting any regressor (including torch MLPs, GPs, trees) whose inputs are config fields, derived features
or loss-curve values; numerical schedule simulation (LR, batch, tokens per step); analytic or toy models of
optimization that take no token input (e.g. noisy quadratic models, power-law fits).

### 3.3 Enforcement
1. Environment (section 3.1): no tokens, no tokenizers, no GPU, no network. This alone makes item 1 near-useless.
2. Runtime guard, a `sitecustomize.py` loaded by the sandbox interpreter (`-I` not allowed to bypass: the
   interpreter is a wrapper that always loads it):
   - `sys.addaudithook` rejects `import` of any module located under `bundle/`, and `compile`/`exec` of source
     that contains 5 or more consecutive non-blank lines identical (after whitespace normalization) to a `model.py`
     or `optimizer.py` in the bundle (fingerprints precomputed per bundle);
   - `torch.nn.Embedding`, `EmbeddingBag`, `functional.embedding`, `MultiheadAttention`, `Transformer*`,
     `functional.scaled_dot_product_attention` raise `T1PolicyError` on construction or call;
   - `ctypes`, `subprocess` launching anything but the sandbox python, and `os.system` are blocked.
3. Logging: every script run, its stdout/stderr (1 MB cap), CPU-seconds, peak RSS, guard events.
4. Post-hoc audit (section 5) on every executed script; flagged sessions get a human review. A confirmed violation
   invalidates the session and is listed on the leaderboard as a violation.

## 4. T2: pilot budget

Adds one tool, `pilot` (harness-provided CLI: `lc-pilot submit pilot.json`, `lc-pilot status`, `lc-pilot get ID`).

- A pilot is a training run of a config in the **target's family pipeline** (same code, data, tokenizer, eval
  set), executed by the fleet's runner, never by agent code. The agent writes only the config; the harness
  validates it, meters it, runs it and returns `losses.json` (+ `evals.json`). Pilot seeds are disjoint from the
  test seeds.
- Pilot model size: at most 1/4 of the target's total parameters. Pilots are therefore scale-extrapolation
  pilots; prefix runs of the target itself are not allowed.
- **Budget** per session, metered as FLOPs = 6 * N_params * tokens (and accelerator-seconds recorded):
  B = r * sum over the K targets of the target's FLOPs, with budget levels **r = 0.3%, 1%, 3%** (one leaderboard
  column each). The harness refuses pilots that would exceed the remaining budget (computed before launch from
  the config).
- Reported per row: score, FLOPs spent (fraction of target FLOPs), accelerator-hours, pilots launched.
- v1 scope: T2 runs only on families whose pipeline has a pilot runner (GPU PyTorch families first). TPU families
  get T2 when the TPU runner exposes the same API.

## 5. Post-hoc audit (`audit_llm_session.py`)
For each session, checks: every tool call is on the tier's allowlist; every read path is inside `bundle/`;
every write path is allowed; T1 scripts contain no `nn.Module` subclass with attention/embedding ops, no import of
bundle paths, no fingerprint match with bundle code; total CPU and token use within caps; T2 pilots within size
and FLOPs rules. Output `audit.json` (pass / fail / flagged + reasons). Leaderboard rows include only sessions with
`pass` or `flagged-and-cleared`.

## 6. Reporting

Per tier: Curve MAE, Final MAE, Final rho (EVAL_SPEC 3) with floor; **tokens per prediction** (input incl.
cache reads, output), **wall time per prediction**, T1 CPU-seconds per prediction, T2 FLOPs fraction; model id;
number of sessions; audit failures. Tiers are never merged into one ranking with the model-only track; the page
shows them in one figure only with tier labels.

## 7. Pilot study (November 2026)
- 20 val runs fixed in advance (spanning ncpl_marin, ncpl_steplaw, nanochat and sizes), 2 sessions of K = 10 per
  tier, T0 and T1 (T2 needs the GPU pilot runner).
- Score with the EVAL_SPEC per-run metrics; compare on the same 20 runs with the retrained baselines
  (train-only selection) and the trivial reference "nearest public run by config distance".
- Record tokens and wall time exactly.
