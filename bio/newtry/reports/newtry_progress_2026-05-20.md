# newtry Progress Report - 2026-05-20

## Baseline

- Final-D4 baseline EER: `0.07289326765188835`
- Full1024 gate baseline EER: `0.07816091954022988`
- Allpairs baseline EER: `0.0927801724137931`
- Current ternary calibrated final EER: `0.07504105090311987`

## Attempts Run

### ExternalSupervisedPretrain-v1

- `E1_head_external_short`: Final-D4 `0.07407389162561576`, deploy `False`.
- `E2_all_tiny_external`: Final-D4 `0.07344991789819376`, deploy `False`.
- Conclusion: external supervised signal did not beat the frozen D4 baseline and worsened allpairs for the better E2 run.

### PriorBQCTDiagnostics-v1

- `M2_margin_mid_batch10`: Final-D4 `0.0726272577996716`, full1024 `0.07816091954022988`, allpairs `0.09145114942528735`, deploy `True` under current common evaluator.
- `M2_margin_mid_batch20`: Final-D4 `0.07230377668308704`, full1024 `0.0799671592775041`, allpairs `0.09195402298850574`, deploy `False`.
- Conclusion: batch20 is the lowest CTM diagnostic, but batch10 is the best deploy-like candidate found today.

### JointV2Best-Reeval

- `G3_layer4_fixed_mask_main_epoch2`: Final-D4 `0.07333825944170772`, full1024 `0.07783251231527094`, allpairs `0.09385775862068965`, deploy `False`.
- Conclusion: the real image-level Joint v2 best does not survive the current common evaluator as an improvement. The old v1 proxy remains a useful upper-bound signal only.

### M2GuardrailContinue-v1

- Best low-EER diagnostic: `C4_m2_lr1e8_epoch21_plus4`, Final-D4 `0.07252873563218391`, full1024 `0.07914614121510673`, deploy `False`.
- Best deploy-like continuation: `C3_m2_lr1e8_plus4`, Final-D4 `0.07272577996715927`, full1024 `0.07799671592775094`, deploy `True` on the 50-seed scan.
- Conclusion: continuing M2 can lower CTM EER, but the stronger updates quickly break the full1024 gate guardrail. None of the continuation checkpoints beat the original `M2_margin_mid_batch10` as a deploy-like candidate.

### CTMTeacherDistill-v1

- Best real-model diagnostic: `D4_layer4_teacher_strong_step30`, Final-D4 `0.07205911330049262`, deploy `False`.
- Best deploy-like candidate in that scheme: `D5_m2_teacher_guardrail_step12`, Final-D4 `0.07252545155993433`, deploy `True` on the 50-seed scan.
- Conclusion: image-level teacher distillation improves D4 in places, but the lowest-EER checkpoints still fail full/allpairs guardrails.

### ScoreFusionDiagnostic-v1

- Best single component: `ofg_g2_w2_sel`, EER `0.06748768472906404`.
- Best final-distance-selected fusion: EER `0.06403940886699508`.
- Conclusion: sub-7 separation exists at score level, but this diagnostic selected on final distances and is not deployable.

### OFGG2-Reeval

- OFG G2 common Final-D4 EER: `0.07193103448275862`.
- Full1024 EER: `0.07865353037766831`.
- Unknown-key EER: `0.0019031198686371104`.
- Deploy: `False`.
- Conclusion: OFG G2 as a hard-binary model is better than baseline D4 but does not cross sub-7 and fails guardrails.

### OFGScoreTeacherDistill-v1

- Best real-model diagnostic: `S1_aligned_score_soft_step12`, Final-D4 `0.07223973727422005`, deploy `False`.
- Best deploy-like candidate: `S2_m2_score_guardrail_step4`, Final-D4 `0.07257471264367817`, deploy `True`.
- Conclusion: OFG score distillation into the BMP-domain HashNet helps slightly, but does not absorb the sub-7 score signal.

### OFGScoreDataHubDistill-v1

- Best deploy-like real-model candidate: `H1_datahub_score_soft_step6`.
- 100-seed Final-D4 EER: `0.07242364532019703`.
- Full1024 EER: `0.07799671592775041`.
- Allpairs EER: `0.09170258620689656`.
- Deploy: `True`.
- Conclusion: using the DataHub PNG domain improves over prior deploy-like candidates, but still does not reach sub-7.

### OFGG2ScoreFusionCalibrated-v1

- Selected frozen score fusion: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`.
- Selection source: calibration/validation only; final test not used for selection.
- Calibration / validation EER: `0.0` / `0.0`.
- Final protocol EER: `0.06683087027914614`.
- Final allpairs EER: `0.09102011494252873`.
- Deploy: `False`.
- Conclusion: this is the first non-final-selected sub-7 result in `newtry`, but it is score-level only and the calibration threshold transfers poorly to final test.

### OFGG2FusionTeacherDistill-v1

- Teacher: calibrated G2 fusion `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`.
- Best result: `F2_h1_fusion_refine_step12`, Final-D4 `0.0724663382594417`, deploy `True`.
- Best sign/soft sample-distill result: `F4_h1_sign_soft_refine_step4`, Final-D4 `0.07249261083743842`, deploy `True`.
- Aligned-start sign/soft probe: best Final-D4 `0.07277504105090311`, deploy `False`.
- Conclusion: the G2 fusion teacher can be made guardrail-safe near H1, but it does not beat H1's 100-seed `0.07242364532019703`; the sub-7 signal remains score-space only.

### MatcherProtocol-v1

- Defined a minimal protected matcher protocol for the fixed G2 score fusion `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`.
- Split the new system into `System-A` full soft/ternary score prototype and `System-B` quantized confidence plus ternary protected variant.
- Produced enrollment, probe matching, score fusion, and security task specs.
- No training, no checkpoint change, no threshold search, and no final-test selection in this phase.
- Conclusion: the next required step is `ThresholdTransfer-v1`; do not continue ordinary model retraining until frozen-threshold transfer is tested.

### ThresholdTransfer-v1

- Fixed fusion: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`; no new fusion-weight search.
- Final optimal reference remains sub-7: EER `0.06683087027914614`, threshold `-1.4001063108444214`.
- Primary frozen calibration threshold: `-3.942713499069214`.
- Final FAR / FRR at primary frozen threshold: `0.00016420361247947455` / `0.9619047619047619`.
- Final balanced error at primary frozen threshold: `0.4810344827586207`.
- Threshold transfer pass: `False`.
- Conclusion: the sub-7 score separation is real as an optimal-threshold reference, but the current calibration/development threshold does not transfer. System-A should not be claimed as deploy-ready without a new threshold-transfer solution.

## Current Best

- Best deploy-like real model: `OFGScoreDataHubDistill-v1 / H1_datahub_score_soft_step6`
- 100-seed Final-D4 EER: `0.07242364532019703`
- Improvement vs Final-D4 baseline: `-0.0004696223316913162`
- Improvement vs ternary calibrated: `-0.002617405582922839`
- Full1024 gate EER: `0.07799671592775041`
- Allpairs EER: `0.09170258620689656`
- Unknown-key EER: `0.000008210180623973729`
- Revocation: `0.409233455657959`
- Deploy candidate under common evaluator: `True`

- Best sub-7 score-level result: `OFGG2ScoreFusionCalibrated-v1 / 0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- Final protocol EER: `0.06683087027914614`
- Final allpairs EER: `0.09102011494252873`
- Caveat: score-level only; `ThresholdTransfer-v1` shows frozen threshold transfer fails, and security is not deploy-ready.

## Recommendation

For deploy-like real model work, continue from `H1_datahub_score_soft_step6` rather than M2. For sub-7 work, the useful lead is no longer generic post-hoc repair; it is the G2 ternary/soft score signal. The next real-model attempt should train against that selected fusion teacher directly and add explicit threshold-transfer validation, because the current score-level sub-7 result has good EER but a bad frozen operating threshold.
