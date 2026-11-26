# NCPL on LossCast val (2026-11-26)

## What was run
- Code: github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law, commit `4f6e64b0144ec0fa8070a4398e3aebe33a8b11b1`
  (2026-02-19; the repo has 3 commits, the other two are "Initial commit" and "update plots"). The authors'
  `tokenize_example` and `ScalingLawForecaster` are imported unchanged; inputs are byte-identical to theirs.
- Checkpoints (HF, both uploaded 2026-02-17):
  `OptimizerStudy/NCPL-final` revision `9c31e1163c9e4cc613ac67e1540ba1aa197cbe68`, pytorch_model.bin sha256 `4d6d4f3b…8905`;
  `OptimizerStudy/NCPL-intermediate` revision `e1a7faeb82fd42daf38858a775021e23dbd9607b`, sha256 `d4a2c1fb…3c0a`.
  Base `Qwen/Qwen3-1.7B`. fp32, TF32 off, one GB200. Batched inference equals one-at-a-time to 1e-6.
- Val = NCPL's OOD val exactly (415 Marin + 694 StepLaw run names match their `ood_val` keys one to one).

## Which data the released checkpoints saw
`src/train.py` trains on `train_tok.pt` only (NCPL `train` keys: 1,708 Marin + 1,517 StepLaw). `in_val` (426 + 370)
and `ood_val` (= our val) are used only for evaluation and checkpoint selection. Our train split contains NCPL train
and in_val (except 44 StepLaw runs we do not have). So the checkpoints were not fit on our val.

## Was the released checkpoint selected on OOD val? (open)
`train.py` saves two checkpoints, `checkpoint_min_val_loss.pt` (best in_val loss) and `checkpoint_min_ood_val_loss.pt`
(best OOD-val loss = our val). The authors' local eval script loads `checkpoint_min_val_loss.pt` by default
(`generate_eval_results.py` line 103), which suggests the paper's numbers come from the in_val-selected checkpoint.
The released `pytorch_model.bin` files carry no training metadata (keys: model_state_dict, base_model_name,
model_class), the model cards and HF commit messages ("Upload folder/README") do not say which checkpoint was
uploaded. **We cannot rule out OOD-val selection of the released weights**; treat NCPL val numbers as possibly
val-selected. Test numbers (hidden runs) are unaffected.

## Which checkpoint matches the paper
The model cards say NCPL-final = final-loss-only training, 20 + 1000 epochs (= `scripts/train_final.sh`, the setup of
Table 1); NCPL-intermediate = final + intermediate losses, 10 + 400 epochs (= `scripts/train_intermediate.sh`).
Table 1 is a final-loss table, so NCPL-final is the matching *recipe*. Its numbers do not match within 10% on Marin
(+12%), and NCPL-intermediate is closer on StepLaw but 23% better than the paper on Marin. The README says "results
vary slightly across different training runs and hardware": the released weights are probably not the exact run
behind Table 1. Both are reported until this is settled.

## Table 1 reproduction (final-loss query "final loss:", labels = NCPL's `final_loss`; 95% bootstrap CI)

| | Marin MAE | Marin RMSE | Marin rho | StepLaw MAE | StepLaw RMSE | StepLaw rho |
|---|---|---|---|---|---|---|
| paper Table 1, NCPL ft 1.7B | 0.0168 | 0.0239 | 0.9299 | 0.0223 | 0.0345 | 0.9837 |
| NCPL-final (released) | 0.0189 [0.0169, 0.0211] | 0.0290 | 0.9473 | 0.0204 [0.0190, 0.0219] | 0.0287 | 0.9893 |
| NCPL-intermediate (released) | 0.0130 [0.0116, 0.0146] | 0.0204 | 0.9256 | 0.0216 [0.0195, 0.0238] | 0.0358 | 0.9851 |

Pre-registered check: MAE within 10% of Table 1 on both sources. Fails on Marin for both checkpoints, passes on
StepLaw for both.

## v1 metrics (curves)
NCPL-intermediate, one query per logged step ("frac: step/max_step", "loss: "), scored with EVAL_SPEC s3 on our
losses.json: Curve MAE Marin 0.0235 [0.0220, 0.0250], StepLaw 0.0347 [0.0307, 0.0390]; Final MAE (curve query at
the last step, vs our last logged loss) 0.0157 / 0.0231. NCPL-final answers curve queries badly (Curve MAE 0.21;
it was never trained on them), so it is not a curve model. nanochat: n/a (NCPL cannot express the config).
**Mode per row**: Table-1 rows use the final-loss query; all v1 rows and every paired comparison in
`baselines_val_v1.md` (incl. Final MAE and Final rho there) use the curve queries of NCPL-intermediate.

## Converter for hidden configs
`losscast_bench/evaluation/ncpl_convert.py` maps our config.json to NCPL's input. Field-by-field check against
NCPL's own inputs (`scripts/check_ncpl_converter.py`): all fields, key order and max_step identical on 5,086 public
runs except Marin `data size` on 188 runs (<= 1.9%; NCPL sometimes uses the nominal sweep budget, sometimes the
actual one). NCPL-intermediate on converted inputs vs its own inputs: StepLaw identical, Marin mean |diff| 1.8e-5
(max 2e-3); MAE unchanged. `baselines/ncpl/predict_ncpl.py` answers a `requests.jsonl` on a GPU.
Two conventions the converter has to reproduce disagree with our StepLaw configs: NCPL's StepLaw model size is
L(4d^2 + 3 d d_ff) (a gated FFN) and its data size is 2x our tokens_total (seq_len 2048, ours says 1024).

## Where the Marin error sits (final-loss query vs NCPL labels, by size / token budget)

| group | n | NCPL-final MAE (bias) | NCPL-intermediate MAE (bias) |
|---|---|---|---|
| 520M, 10B tokens | 307 | 0.0110 (+0.0071) | 0.0104 (-0.0048) |
| 520M, 21B | 42 | 0.0230 (+0.0230) | 0.0079 (+0.0053) |
| 520M, 42B | 27 | 0.0272 (+0.0272) | 0.0076 (+0.0059) |
| 1.2B, 24B | 26 | 0.0566 (+0.0566) | 0.0344 (+0.0332) |
| 1.2B, 48B / 96B / 193B | 13 | 0.057-0.150 (+0.06 to +0.08) | 0.045-0.082 |
| all 520M | 376 | 0.0135 (+0.0103) | 0.0099 (-0.0029) |
| all 1.2B | 39 | 0.0710 (+0.0607) | 0.0428 (+0.0311) |

Both checkpoints over-predict the loss of the largest, longest runs, NCPL-final much more. The 39 1.2B runs
(9% of Marin val) carry about a third of NCPL-final's pooled Marin MAE, so the pooled number is sensitive to how a
given checkpoint extrapolates at the top end; a 10-20% difference between training runs is plausible from this alone.
Marin val is 74% 520M-10B runs, which is also why v1 reports per-family numbers with CIs rather than one pooled figure.
