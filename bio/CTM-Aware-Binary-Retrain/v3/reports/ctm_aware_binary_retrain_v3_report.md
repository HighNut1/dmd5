# CTM-Aware Binary Retrain v3 Report

## 1. 目的

V3 是 CTM-aware hard/tail 的 guardrail repair，不是扩大训练。核心目标是把 V2 的 weighted Hamming gap 收益转化成 deploy-feasible candidate。

## 2. V2 结果回顾

V2 hard pair mining active，weighted Hamming gap improved，selected-bit quality improved；best 为 H5_tail_gap_no_preserve_diagnostic / batch8。但 deploy=false，失败原因集中在 gate/allpairs/overlap。因此 V3 做弱 tail、weak preserve、selected preserve 和 dense early stop。

## 3. V3 方法

V3 降低 lambda_tail，加入 weak high-confidence preserve 和 selected high-confidence preserve，并在 batch3-12 设置密集早停窗口。不做 multi-key，不做 memory bank，不从旧 CTM-aware 或 margin checkpoint 初始化。

## 4. R0 / Z0 门禁

R0 reproduced=True，Z0 reproduced=True。selected bits available=True，weights_available=True，num_selected_bits=768。

## 5. Guardrail repair 是否生效

gate_repaired=True，allpairs_repaired=True，overlap_repaired=True。按 role priority 的 best selected row=G7_v2_best_recheck_no_preserve / batch3，distance_to_deploy_guardrail=0.00043616584564860894。best deploy-feasible repair=G5_tail_selected_preserve / batch12，gate=0.07816091954022988，allpairs=0.09177442528735633，overlap=0.056689453124999956，distance=0.0。best preserve repair group=G1_tail_weak_preserve / batch12，distance=0.0。

## 6. CTM compatibility 是否保留

weighted_gap_retained=False，weighted_gap_above_r0=False，selected_quality_above_r0=True。best weighted_hamming_gap=0.2891308902714835，selected_bit_quality_gap=0.4366154667010843，tail_gap=0.11777812242507935。

## 7. Protected-template 性能

best frozen CTM EER=0.07281609195402299，recomputed CTM EER=0.07267816091954021，unknown-key EER=0.0，fixed unknown FAR=NaN，revocation=0.4090311247110367。

## 8. Raw binary geometry

best gate=0.07848932676518884，all-pairs=0.09288793103448276，overlap=0.056689453124999956，bit_flip=0.00013834635416666666，high_conf_flip=0.0。

## 9. 与 V1 / V2 / margin V3 对比

exceeds_ctm_aware_v1=True，exceeds_ctm_aware_v2=True，exceeds_v3_margin_refinement=True。V2 best CTM=0.07283743842364532，margin V3 best CTM=0.07283251231527092。

## 10. Candidate selection

best candidate=G7_v2_best_recheck_no_preserve / batch3，role=ctm_compatibility_retained_but_guardrail_failed。deploy_candidate_available=True，best deploy-feasible repair=G5_tail_selected_preserve / batch12，deploy role=preserve_too_strong_loss_of_ctm_gain。strong=False，guardrail_repair_progress=True，no_preserve_tradeoff_confirmed=False。

## 11. 是否继续下一步

recommend_ctm_aware_v4_stability=False，recommend_stop_ctm_aware_training=True，recommend_try_multikey_or_memorybank=False，recommend_integrate_to_paper_analysis=True。

skipped / failed items:
- none
