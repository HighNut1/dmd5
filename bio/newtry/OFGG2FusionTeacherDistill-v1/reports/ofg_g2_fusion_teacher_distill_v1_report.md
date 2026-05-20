# OFGG2FusionTeacherDistill-v1 Report

## Purpose

- Try to move the calibrated OFG G2 sub-7 score signal into a real HashNet.
- Teacher fusion is the frozen result from `OFGG2ScoreFusionCalibrated-v1`:
  `0.05*g2_soft_b10_sel + 0.95*g2_ternary_t02_sel`.
- Calibration-pair robust normalization is fitted before training and final test is not used for training.

## Groups

- `F1_aligned_fusion_gentle`: pair-fusion teacher from aligned checkpoint.
- `F2_h1_fusion_refine`: pair-fusion teacher starting from current best `H1_datahub_score_soft_step6`.
- `F3_head_fusion_probe`: head-only pair-fusion probe from aligned checkpoint.
- `F4_h1_sign_soft_refine`: starts from H1 and adds G2 high-confidence sign plus soft-b10 sample losses.
- `F5_aligned_sign_soft_probe`: aligned checkpoint with sign plus soft-b10 sample losses.

## Results

- Best in this scheme: `F2_h1_fusion_refine_step12`
  - Final-D4 EER: `0.0724663382594417`
  - Full1024 EER: `0.07799671592775041`
  - Allpairs EER: `0.09170258620689656`
  - Deploy candidate: `True`
- Best sign/soft sample-distill result: `F4_h1_sign_soft_refine_step4`
  - Final-D4 EER: `0.07249261083743842`
  - Full1024 EER: `0.07799671592775041`
  - Allpairs EER: `0.09159482758620689`
  - Deploy candidate: `True`
- Best aligned-start result: `F5_aligned_sign_soft_probe_step12`
  - Final-D4 EER: `0.07277504105090311`
  - Deploy candidate: `False`

## Conclusion

The calibrated G2 fusion signal is not directly absorbable by the current real
HashNet training surface. Starting from H1 keeps guardrails intact but does not
beat H1's 100-seed result `0.07242364532019703`. Starting from aligned or
head-only updates tends to damage full1024/allpairs geometry.

This confirms that the sub-7 result is currently a score-space advantage, not
yet a checkpoint-level improvement.

## Artifacts

- `run_ofg_g2_fusion_teacher_distill_v1.py`
- `results/F1_aligned_fusion_gentle_summary_eval_rows.csv`
- `results/F2_h1_fusion_refine_summary_eval_rows.csv`
- `results/F3_head_fusion_probe_summary_eval_rows.csv`
- `results/F4_h1_sign_soft_refine_summary_eval_rows.csv`
- `results/F5_aligned_sign_soft_probe_summary_eval_rows.csv`

