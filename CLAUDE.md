# LossCast-Bench

A benchmark for predicting LLM pretraining loss curves from training recipes.

## v1 rules (read first)

- Normative specs: `spec/EVAL_SPEC.md` (hidden test, metrics, seeds and floor, NCPL comparison, eval server),
  `spec/LLM_TRACK.md` (T0/T1/T2 boundaries and enforcement), `spec/DATA_FLEET.md` (run format for new data).
- `val` is a public tuning split. A val number is "clean" only if every choice was made on `train`; otherwise
  label it `val-selected`. Leaderboard claims are made on the hidden test only.
- Hidden test configs and curves never enter this repository (`data/test/` is git-ignored).
- Run directories given to predictors contain only `config.json`, `model.py`, `optimizer.py` (+ `losses.json`
  for public runs). Never pass `train.log` or other files: nanochat `train.log` contains the full loss curve.

## Project Structure

```
data/{split}/{run_id}/       # Per-run directories
  config.json                # Training configuration (model, optimizer, data, schedule)
  losses.json                # Loss curve: {"step": loss_value, ...}
  model.py                   # Self-contained PyTorch model (optional for data contributions)
  optimizer.py               # Custom optimizer if non-standard (optional)

raw_data/marin/              # A few raw Marin WandB exports kept as conversion examples
spec/                        # v1 specs (normative)
fleet/                       # v1 data-fleet trainers (gpu/, tpu/)

scripts/                     # CLI tools: eval, baseline, download, validate
losscast_bench/              # Python package: data loading, metrics, baselines
```

## Key APIs

- `from losscast_bench.data import load_split, list_runs, list_splits`
- `load_split("val")` returns `(configs, ground_truths)` by scanning `data/val/*/`
- CLI: `losscast-eval --split val -p predictions.json`

## Data Schema Decisions

### eval_dataset field (required in config.json)
Identifies what loss is being measured. Losses are only comparable across runs with the same `tokenizer` + `eval_dataset`.

- Marin data: `eval_dataset: "c4_en"` — uses `eval/paloma/c4_en/loss` from WandB (true eval loss on C4 English validation set)
- StepLaw data: `eval_dataset: "train"` — uses pretraining loss (no separate eval set)
- General: use the name of the validation dataset, e.g. `"fineweb"`, `"c4"`, `"pile"`

### losses.json format
- Keys are step numbers as strings, values are loss (cross-entropy, nats)
- Steps should be at every `eval_interval` through `total_steps`
- Example: `{"0": 12.21, "1000": 4.29, "2000": 3.99, ...}`

### Run ID convention
Format: `{contributor}_{params}_{dataset}_{schedule}`
For Marin conversions: `marin_{size}_{tokens}_{optimizer}` (e.g., `marin_130m_2b_mudam`)

## Data Sources

### Marin (Fantastic Optimizers paper)
- WandB: `stanford-mercury/optimizer-scaling`
- 130M–1.2B params, multiple optimizers (AdamW, Muon, Mudam, Shampoo, etc.)
- Eval: Paloma benchmark with multiple domains; we use `eval/paloma/c4_en/loss`
- Training data: Marin's DCLM mix (to be confirmed by a reproduction run), Llama-3 tokenizer (vocab 128,256), seq_len 4096, FFN 4d, untied embeddings

### StepLaw
- WandB: `billzid/predictable-scale`
- 215M–1B params, AdamW only, fine-grained LR/batch-size sweeps
- Loss: pretraining loss (no separate eval set)

### NCPL Paper (Zhang, Wen, Ma 2026, arXiv 2602.10300)
- Published dataset: `huggingface.co/datasets/zhqwqwq/NCPL-Pretraining-Logs`
- 3,225 train + 796 ID val + 1,109 OOD val runs from both Marin and StepLaw
- OOD split = models >430M params

## Contributing

See CONTRIBUTE.md for the full pipeline. Two Claude skills help with data contribution:

- **schema-creator** (`.claude/skills/schema-creator/`): Creates config.json + losses.json from training artifacts (WandB runs, logs, CLI args, source code). For nanochat runs, uses `scripts/nanochat_to_bench.py` under the hood and copies raw source code as-is.
- **code-rewriter** (`.claude/skills/code-rewriter/`): Converts framework-coupled code (HuggingFace, custom repos) into standalone PyTorch model.py / optimizer.py. NOT needed for nanochat — its code is already clean PyTorch.
