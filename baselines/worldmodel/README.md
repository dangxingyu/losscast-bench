# engine: LLM loss world model (LossCast-Bench v1)

Fine-tunes an open LLM (Qwen3) into a predictor of the eval loss at every checkpoint of a pretraining run, from the
run's recipe (config.json as text, optionally model.py / optimizer.py). Full report, journal (pre-registered
predictions and outcomes) and result files: `shared/results/worldmodel/` of the v1 run (workspace `notes/`).

## Results (val, public tuning split; Curve MAE, 95% CI; every choice made on an internal dev split of train)

| predictor | Marin (415) | StepLaw (694) | nanochat (220) |
|---|---|---|---|
| NCPL-intermediate (released, run by us) | 0.0235 [0.0221, 0.0250] | 0.0347 [0.0309, 0.0397] | n/a |
| `xgboost_ultimate_kfold` (train-only) | 0.0272 | 0.0319 | 0.2185 |
| NCPL's recipe trained by us (2 + 24 epochs; NCPL: 10 + 400) | 0.0319 [0.0297, 0.0342] | 0.0409 [0.0373, 0.0449] | n/a |
| **this model**: Qwen3-1.7B, all sources, JSON text, head C, refit on train | **0.0278 [0.0262, 0.0295]** | **0.0394 [0.0351, 0.0442]** | 0.653 |

Over three training seeds this model is at Marin 0.0277 (0.0265-0.0289), StepLaw 0.0411 (0.0394-0.0425), nanochat
0.641; NCPL-intermediate is better than every seed (paired +0.003..+0.008). Final-loss MAE moves by ~0.02 between seeds (Marin 0.0132 vs 0.0326), so no
final-loss claim is made. Qwen3-8B gave no gain over 1.7B at equal data; Qwen3-30B-A3B (LoRA) was not affordable
on one GPU; code inputs were inconclusive (see the report). On the fleet families, data is the main lever: with all
2,149 public fleet runs instead of a third, stable dev runs of the hidden-test family A-MARIN-NCC go from 0.325 to
0.183 Curve MAE (paired -0.143 [-0.191, -0.096]); runs that diverge (final loss > 5) remain mispredicted.

## Layout
- `setup_pod.sh`: idempotent GPU-pod setup (venv /root/venv; torch cu128 aarch64; transformers 4.57; NCPL code at
  pinned commit 4f6e64b; Qwen3-1.7B and NCPL-intermediate at pinned revisions; `EXTRA_MODELS="Qwen/Qwen3-8B ..."`
  for more bases; unpacks `data/` to /root/cache/data and `data2/` to /root/cache/data2).
- `pack_data.py`: run where the repo is; packs the public train/val runs into `data/lcdata.tar.gz.part*` (data v1,
  repo at the start of the run) or `--out data2` (data v2, repo commit in data2/SOURCE.txt) and fixes the internal dev
  split (docstring). Only config.json, losses.json, model.py, optimizer.py are read.
- `wm/data.py`: renderers (`ncpl`: NCPL's exact input; `json`: config.json as `key: value` text restricted to the
  eval-server request allowlist; `json+code`; `jsonnum`), Chinchilla terms, training-point rules.
- `wm/model.py`: NCPL-compatible forecaster (same state-dict keys as NCPL's ScalingLawForecaster) with packed query
  blocks: 4D block mask + positions restarted per block = one sequence per query (checked to 2e-6); `collate_causal`
  is the cheaper causal variant (queries also see earlier queries; worse, see JOURNAL e0017).
- `wm/baseline.py`: per-family Chinchilla curve baseline L(N, D_t) (head C).
- `wm/evalutil.py`: fp32 prediction on every logged step and v1 scoring (`lcb/v1.py` is the repo's
  `losscast_bench/evaluation/v1.py`, unchanged; `lcb/ncpl_convert.py` the repo's NCPL converter).
- `train_wm.py`: training; fit on train minus dev, select on dev, optional refit on all train (`--refit`) or a fixed
  recipe on all train (`--no-dev`, `--include-val` for the test-leaderboard model), `--save-ckpt`.
- `predict_wm.py`: eval-server entry point, requests.jsonl -> predictions.json, from a saved checkpoint.
- `make_requests.py`: requests.jsonl from public runs (end-to-end check of predict_wm.py).
- `check_ncpl.py`: pipeline control with the released NCPL-intermediate. `check_inkling.py`, `probe_lengths.py`,
  `diag_baseline.py`: probes. `compare.py`: scores + paired bootstraps. `analyze.py`: stable/diverged breakdown.
- `report/make_figs.py`: report figures from notes/results.

## Commands for every reported number
Each runs in the pod after `cd engine && bash setup_pod.sh && source /root/venv/bin/activate`; `O` is an output dir
(small files only; predictions go to /root/wm_out/NAME). `H` = `--query tok --loss huber --baseline curve` (head C).

| result | command |
|---|---|
| pipeline control (e0004) | `python check_ncpl.py --out O/check_ncpl` |
| rung 1 control (e0006) | `python train_wm.py --name r1_ctrl --out O/r1_ctrl --s1-epochs 2 --s2-epochs 32 --eval-every 4 --refit --eval-val-each` |
| rung 1c lr 3e-5 (e0011) | `... --name r1c_lr3 --s2-lr 3e-5 --s1-epochs 2 --s2-epochs 32 --eval-every 4 --eval-val-each` |
| rung 3b / 3c (e0011) | `... --name r3b --query tok --loss huber --baseline ncpl ...` / `... --name r3c H ...` (2 + 32 epochs, eval every 4) |
| baselines alone (e0010) | `python diag_baseline.py` |
| rung 2a json, all families (e0014) | `python train_wm.py --name r2a_json --families all --mode json H --s1-epochs 2 --s2-epochs 20 --eval-every 4 --eval-val-each` |
| rung 2a'/2b' causal (e0017) | add `--attn causal --max-tokens 8000`; 2b': `--mode json+code --code-chars 12000` |
| rung 5a half data (e0015) | `... --name r5a_half --families all --mode json H --train-frac 0.5 --s2-epochs 40 --eval-every 8 --eval-val-each` |
| rung 4a Qwen3-8B (e0016) | `EXTRA_MODELS=Qwen/Qwen3-8B bash setup_pod.sh; python train_wm.py --name r4a_8b --base /root/cache/models/Qwen3-8B H --s1-epochs 2 --s2-epochs 32 --eval-every 8 --eval-val-each --fused` |
| rung 4b 30B-A3B LoRA (e0018) | `--name r4b_30b --base /root/cache/models/Qwen3-30B-A3B --base-dtype bf16 --lora 32 --lora-targets q_proj,k_proj,v_proj,o_proj --s2-lr 1e-4 --time-budget 6000 H ...` |
| rung 4c 1.7B LoRA, r3c rerun (e0018) | `--name r4c_lora17 --base-dtype bf16 --lora 32 --lora-targets q_proj,k_proj,v_proj,o_proj --s2-lr 1e-4 H ...`; `--name r3c_rerun H ...` |
| final model, train only (e0020) | `python train_wm.py --name final_tr --families all --mode json H --no-dev --s1-epochs 2 --s2-epochs 20 --save-ckpt` |
| final model for the test (e0020/e0022) | add `--include-val` (and `WM_DATA=/root/cache/data2` for data v2) |
| eval-server path (e0021) | `python make_requests.py --split val --out R.jsonl && python predict_wm.py --requests R.jsonl --out P.json --ckpt /root/ckpt_final_tr.pt` |
| rung 5 data v2 (e0025) | `WM_DATA=/root/cache/data2 python train_wm.py --name r5b_v2_full --families all --mode json H --s1-epochs 2 --s2-epochs 20 --eval-every 4`; one third: `--fleet-frac 0.333`; then `analyze.py --split dev --pred full=... --pred third=... --pair full:third` |
| seed reference (e0026/27) | the r5b command with `--name r5b_v2_full_s1 --seed 1`; `analyze.py --pair s1:s0` |
| recommended hidden-test model | `WM_DATA=/root/cache/data2 python train_wm.py --name final_v2_trval --families all --mode json H --no-dev --include-val --s1-epochs 2 --s2-epochs 20 --save-ckpt`, then `predict_wm.py --ckpt /root/ckpt_final_v2_trval.pt` |

Checkpoints are 7 GB (1.7B, fp32) and live on the pod only; rerun the training command to rebuild one (about 35 min
on one GB200 for the final model).
