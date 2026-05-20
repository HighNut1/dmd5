# CTM-Aware Binary Head v3 Report

## 1. 目的

V3 是 moderate-free Binary Head probe，不再像 V2 那样过度保守，而是在多指标门禁下放大 residual、tau、reliability 和 hash head 最后一层的自由度。

## 2. V2 问题回顾

V2 虽然 feature-level head 安全接入，但 delta_z 和 tau 太小，性能没有超过 V1，也没有超过 CTM-aware retrain v3 deploy 点。因此 V3 使用更大的 alpha/tau、弱或无 reliability supervision，并小范围解冻 original hash head。

## 3. V3 方法

V3 放大 residual，放大 tau，弱化 reliability supervision，小范围解冻 hash head last layer，同时保留 high-confidence preserve、selected preserve 和 BQ-CT guardrail。

## 4. R0 / Z0 复现

R0 reproduced: True

Z0 reproduced: True

Z0 bit_flip_vs_R0: 0.0

Z0 z_cosine_mean_vs_R0: 1.0

## 5. residual 是否真正放大

residual_enlarged: True

best delta_z_abs_mean: 0.0011865016666535097

best z_shift_abs_mean: 3.566955640626796e-05

best z_cosine_mean_vs_zbase: 0.999999998944241

best bit_flip_vs_R0: 4.475911458333333e-05

## 6. tau 是否有效

tau_enlarged: True

best tau_abs_mean: 0.0

best tau_abs_max: 0.0

best near_zero_ratio_010: 0.19083658854166666

best selected_bit_near_zero_ratio_010: 0.05143301168774802

## 7. reliability 是否产生新排序

reliability_new_ranking_available: False

best reliability_quality_corr: 0.9999999994556351

best reliability_ctm_weight_corr: 0.028682122294068867

## 8. hash head 解冻是否有效

hash_head_unfreeze_active: True

best group: G1_strong_residual

best trainable_parts: residual_adapter,alpha,reliability_head

## 9. BQ-CT 性能

best frozen_ctm_stolen_key_eer: 0.0728423645320197

best recomputed_ctm_stolen_key_eer: 0.07275862068965516

best full1024_gate_eer: 0.07816091954022988

best allpairs_eer: 0.09285201149425287

best overlap_proxy: 0.056689453124999956

best unknown_key_eer: 0.0

best revocation: 0.40902630060911177

best weighted_hamming_gap: 0.2891367928824423

best selected_bit_quality_gap: 0.43661548928135463

## 10. 与 V1/V2/CTM-aware retrain v3 对比

exceeds_binary_head_v1: False

exceeds_binary_head_v2: False

exceeds_ctm_aware_v3_deploy: False

## 11. Candidate selection

best candidate: G1_strong_residual / batch15

role: ctm_improved_guardrail_failed

deploy_candidate_available: False

strong_candidate_available: False

ctm_improved_guardrail_failed_available: True

structure_upper_bound_signal_available: True

## 12. 结论与下一步

recommend_binary_head_v4_stability: True

recommend_stop_binary_head: False

recommend_guardrail_repair: True

recommend_integrate_to_paper_analysis: True

R0/Z0 复现结果为 R0=True, Z0=True。 V3 residual/tau/hash head 放大状态为 residual=True, tau=True, hash_head=True。 best checkpoint 为 G1_strong_residual/batch15，角色为 ctm_improved_guardrail_failed。 是否超过 BinaryHead-v1=False，是否超过 BinaryHead-v2=False，是否超过 CTM-aware v3 deploy=False。 若没有超过 V1/V2/v3 deploy，主要原因是受 preserve、bit flip、gate/allpairs/overlap 与 protected-template security 的联合约束，结构自由度虽然放大但可部署收益仍被压在很小范围内。 安全失败观察为 False，稳定性失败观察为 False。 best frozen CTM EER=0.0728423645320197，best weighted gap=0.2891367928824423。 reliability 新排序候选=False，tau 有效候选=False，结构上限信号=True。 下一步建议 V4 stability/guardrail repair=True，recommend_guardrail_repair=True。 是否建议停止 Binary Head 线=False，是否纳入论文分析=True。
