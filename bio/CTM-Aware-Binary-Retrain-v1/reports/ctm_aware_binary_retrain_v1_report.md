# CTM-Aware Binary Retrain v1 Report

## 1. 目的

本阶段是新的 CTM-aware 二值化训练线，不是 margin retrain V4。目标是让二值化训练过程显式感知 CTM selected bits、reliability weights 和 weighted Hamming 匹配方式，并验证这种训练信号是否比单纯把 z_prebinary 推离 0 更贴近 protected-template matching。

## 2. 与混沌阈值 / margin retrain 的区别

混沌阈值改变的是 b_i = sign(z_i - tau_i) 的阈值。margin retrain 主要让 z_prebinary 远离 0，降低 sign 边界附近的不稳定性。CTM-aware retrain 则在训练阶段直接模拟 CTM selected-bit soft weighted Hamming，让二值化优化对齐后续 protected-template matching。

## 3. CTM mask / weight 读取

selected bits available=True, num_selected_bits=768, weights_available=True, weights_fallback_uniform=False。source=Final-D4-Freeze reconstructed_top_reliable_bits。notes=explicit per-bit index list was not present in Final-D4-Freeze artifacts; reconstructed from train reliability and frozen D4 G。

## 4. R0 / Z0 门禁

R0 reproduced=True，Z0 reproduced=True。R0 gate=0.07816091954022988，allpairs=0.0927801724137931，overlap=0.056689453124999956，frozen CTM=0.07289326765188835，unknown=0.0，revocation=0.4090270671248436。

## 5. CTM-aware loss 是否生效

ctm_proxy_loss_active=True，pair_loss_active_ratio_mean=1.0。首条 trace gap=0.19410434365272522，末条 trace gap=0.1864868700504303，ctm_proxy_gap_improved=True。

## 6. CTM compatibility 是否改善

R0 selected_bit_quality_gap=0.43661274332468797，weighted_hamming_gap=0.28913826828261524。best selected_bit_genuine_distance=0.04443466887572294，selected_bit_impostor_distance=0.4810517967231726，selected_bit_quality_gap=0.4366171278474497，weighted_hamming_gap=0.2891318842548598。weighted_hamming_gap_improved=False，selected_bit_quality_improved=True。

## 7. Protected-template 性能

best frozen CTM EER=0.07284893267651889，recomputed CTM EER=0.07286371100164203，unknown-key EER=0.0，fixed unknown FAR=nan，revocation=0.4090379574894905。

## 8. Raw binary geometry 是否被破坏

best gate=0.07816091954022988，all-pairs=0.09191810344827586，overlap=0.056689453124999956，bit_flip=0.00022786458333333334，high_conf_flip=0.0。preserve best bit_flip=0.00013020833333333333，no-preserve best bit_flip=0.00014241536458333334，preservation_needed=True。

## 9. Candidate selection

best candidate=C3_ctm_gap_light / batch10，role=deploy_ctm_aware_candidate。strong=False，deploy=True，safe_ctm_compatibility_improvement=False。

## 10. 与 V3 margin refinement 对比

V3 best CTM EER guardrail=0.07283251231527092，本轮 best frozen CTM EER=0.07284893267651889。是否超过 V3=False。如果未超过但 weighted gap 或 selected-bit quality 改善，可作为 CTM-aware-v2 的依据；v2 优先考虑更稳定的 pair 构造和小规模 hard negative pairs，multi-key mask ensemble 不应先于基础代理信号确认。

## 11. 结论

recommend_ctm_aware_v2=True，recommend_stop_ctm_aware=False，recommend_integrate_to_paper_analysis=True。

skipped / failed items:
- none
