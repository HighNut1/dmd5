# OFGScoreDataHubDistill-v1 Report

## Purpose

- Distill the OFG G2 score signal into the real `FingerprintHashNet`.
- Unlike `OFGScoreTeacherDistill-v1`, this run trains and exports on DataHub standard PNG paths, the same input domain used by OFG.
- No final-test data is used for training.

## Best Real-Model Result

- Best 50-seed candidate: `H1_datahub_score_soft_step6`
- 50-seed Final-D4 EER: `0.0724696223316913`
- 100-seed Final-D4 EER: `0.07242364532019703`
- 100-seed delta vs Final-D4 baseline: `-0.0004696223316913162`
- Full1024 gate EER: `0.07799671592775041`
- Allpairs EER: `0.09170258620689656`
- Unknown-key EER: `8.210180623973729e-06`
- Revocation: `0.409233455657959`
- Deploy candidate under common evaluator: `True`

## Other Groups

- `H1_datahub_score_soft_step12`: Final-D4 `0.07247947454844007`, deploy `True`.
- `H1_datahub_score_soft_step24`: Final-D4 `0.07288013136288998`, full1024 worsened, deploy `False`.
- `H2_datahub_score_strong`: best Final-D4 `0.07276518883415435`, full1024 worsened, deploy `False`.
- `H3_datahub_layer3_probe`: best Final-D4 `0.07344827586206897`, deploy `False`.

## Conclusion

DataHub-domain distillation gives a small but stable real-model gain and produces
the best deploy-like candidate found in `newtry` so far. It does not reach sub-7
EER. Stronger teacher pressure and opening layer3 both degrade the frozen D4
geometry.

## Artifacts

- `run_ofg_score_datahub_distill_v1.py`
- `results/H1_datahub_score_soft_step6_100seed/eval_summary.json`
- `results/H1_datahub_score_soft_summary_eval_rows.csv`
- `results/H2_datahub_score_strong_summary_eval_rows.csv`
- `results/H3_datahub_layer3_probe_summary_eval_rows.csv`

