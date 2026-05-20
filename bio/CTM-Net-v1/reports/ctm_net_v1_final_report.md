# CTM-Net-v1 Final Report

## 1. Why CTM-Net
CTM-Net-v1 tests whether the 1024-bit raw binary representation can be trained to be naturally friendlier to the Final-D4 / CTM selected-bit matching objective, instead of treating CTM only as a post-training selector.

## 2. Difference From Final-D4 Post-Processing
Final-D4 keeps the raw model fixed and selects/matches bits after training. CTM-Net-v1 keeps the deployment form unchanged, but adds selected-bit matching losses during ResNet34 / hash-head training.

## 3. R0 Replay Anchor
R0 replay valid: True. R0 EER: 0.0727224958949097. Source baseline EER: 0.07289326765188835.

## 4. E1/E2/E3 Training Status
- E1_head_only_fixed_selector (default): trained=True, evaluated=True, frozen_d4_eer=0.07371100164203613, checkpoint=/root/autodl-tmp/cui/bio/CTM-Net-v1/checkpoints/E1_head_only_fixed_selector/default/last.pth
- E2_layer4_head_fixed_selector (default): trained=True, evaluated=True, frozen_d4_eer=0.07720689655172414, checkpoint=/root/autodl-tmp/cui/bio/CTM-Net-v1/checkpoints/E2_layer4_head_fixed_selector/default/last.pth
- E3_rab_hardpairs_10 (default): trained=True, evaluated=True, frozen_d4_eer=0.07432676518883415, checkpoint=/root/autodl-tmp/cui/bio/CTM-Net-v1/checkpoints/E3_rab_hardpairs_10/default/last.pth
- E3_rab_hardpairs_20 (default): trained=True, evaluated=True, frozen_d4_eer=0.07605090311986863, checkpoint=/root/autodl-tmp/cui/bio/CTM-Net-v1/checkpoints/E3_rab_hardpairs_20/default/last.pth

## 5. Best Experiment
Best experiment: E1_head_only_fixed_selector. Best checkpoint: /root/autodl-tmp/cui/bio/CTM-Net-v1/checkpoints/E1_head_only_fixed_selector/default/last.pth. Best frozen D4 EER: 0.07371100164203613.

## 6. Selected-Bit Loss Outcome
Best frozen D4 EER is 0.07371100164203613 vs baseline 0.07289326765188835. This determines whether selected-bit training improved the frozen D4 metric.

## 7. Full1024 / Allpairs / Overlap Guardrails
Best full1024 EER: 0.07914614121510673; allpairs EER: 0.09536637931034483; overlap proxy: 0.056640625.

## 8. Unknown / Revocation
unknown_key_eer=0.0, revocation=0.4090328508615494, security_eval_available=True, security_eval_mode=reused_final_d4_anchor.

Important limitation: E1/E2/E3 unknown/revocation metrics use `reused_final_d4_anchor`; they are not checkpoint-specific security evaluations.

## 9. RAB Hard-Pairs
- E3_rab_hardpairs_10 final_d4_false_accept_pairs: available=True, pair_count=25, movement_mean=-0.005416666666666664
- E3_rab_hardpairs_10 final_d4_false_reject_pairs: available=True, pair_count=15, movement_mean=-0.0012152777777777678
- E3_rab_hardpairs_10 rab_corrected_fa_pairs: available=True, pair_count=25, movement_mean=-0.00328125
- E3_rab_hardpairs_10 rab_new_fa_pairs: available=True, pair_count=19, movement_mean=-0.005345394736842108
- E3_rab_hardpairs_10 region_disagreement_pairs: available=True, pair_count=25, movement_mean=-0.010989583333333329
- E3_rab_hardpairs_10 global_block_disagreement_pairs: available=True, pair_count=25, movement_mean=-0.01005208333333333
- E3_rab_hardpairs_20 final_d4_false_accept_pairs: available=True, pair_count=25, movement_mean=-0.008333333333333333
- E3_rab_hardpairs_20 final_d4_false_reject_pairs: available=True, pair_count=15, movement_mean=-0.0016493055555555506
- E3_rab_hardpairs_20 rab_corrected_fa_pairs: available=True, pair_count=25, movement_mean=-0.005677083333333335
- E3_rab_hardpairs_20 rab_new_fa_pairs: available=True, pair_count=19, movement_mean=-0.005139802631578953
- E3_rab_hardpairs_20 region_disagreement_pairs: available=True, pair_count=25, movement_mean=-0.01166666666666666
- E3_rab_hardpairs_20 global_block_disagreement_pairs: available=True, pair_count=25, movement_mean=-0.011874999999999998

## 10. Candidate Decision
deploy_candidate=False; strong_candidate=False; diagnostic_candidate=False; invalid_candidate=False.

Because security_eval_mode is reused_final_d4_anchor for trained checkpoints, any improving checkpoint should be treated as diagnostic unless a checkpoint-specific unknown/revocation pipeline is run.

## 11. Recommendations
recommend_ctm_net_v2_multikey=False
recommend_spatial_attention=False
recommend_rab_hardpair_distillation=True
recommend_stop_ctm_net=True
stop_reason=No E1/E2/E3 default checkpoint improved over the source baseline.

## 12. Implemented / Actually Trained / Actually Evaluated / Unavailable
Implemented:
- E1 head-only fixed selector training
- E2 layer4+head fixed selector training
- E3 RAB hardpair 10/20 ablation when hardpair bank is available
- per-checkpoint frozen D4/full1024/allpairs/overlap/drift/security-anchor evaluation

Actually trained: ['E1_head_only_fixed_selector', 'E2_layer4_head_fixed_selector', 'E3_rab_hardpairs_10', 'E3_rab_hardpairs_20']
Actually evaluated: ['E1_head_only_fixed_selector', 'E2_layer4_head_fixed_selector', 'E3_rab_hardpairs_10', 'E3_rab_hardpairs_20', 'R0_replay']

Unavailable:
- No unavailable metrics for the selected best trace.

## 13. Trace Rows
- E1_head_only_fixed_selector quick: frozen=0.07356321839080461, full1024=0.07816091954022988, allpairs=0.09324712643678161, diagnostic=False, deploy=False
- E1_head_only_fixed_selector default: frozen=0.07371100164203613, full1024=0.07914614121510673, allpairs=0.09536637931034483, diagnostic=False, deploy=False
- E2_layer4_head_fixed_selector default: frozen=0.07720689655172414, full1024=0.08078817733990148, allpairs=0.0949712643678161, diagnostic=False, deploy=False
- E3_rab_hardpairs_10 default: frozen=0.07432676518883415, full1024=0.07766830870279146, allpairs=0.09482758620689655, diagnostic=False, deploy=False
- E3_rab_hardpairs_20 default: frozen=0.07605090311986863, full1024=0.07865353037766831, allpairs=0.09450431034482759, diagnostic=False, deploy=False
- R0_replay r0_anchor: frozen=0.0727224958949097, full1024=0.07816091954022988, allpairs=0.0927801724137931, diagnostic=False, deploy=False
