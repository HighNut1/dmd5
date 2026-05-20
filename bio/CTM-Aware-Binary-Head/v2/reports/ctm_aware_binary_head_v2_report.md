# CTM-Aware Binary Head v2 Report

## 1. 目的

本阶段是 feature-level Binary Head 验证，不是 V1 的 prebinary passthrough，也不是继续 loss-only retrain。目标是验证 residual-safe feature Binary Head 是否能释放模型结构级二值化优化能力。

## 2. V1 问题回顾

V1 Z0 无损并出现 deploy candidate，但 V1 主要使用 baseline_prebinary_passthrough，没有超过 CTM-aware v3 deploy 点，selected-bit quality 也没有超过 R0。因此 V2 推进到 backbone feature 上的 residual head。

## 3. 模型结构

V2 使用 feature extractor 产生 feature，original hash head 产生 z_base，residual_adapter 产生 delta_z，并用 z_raw=z_base+alpha*delta_z。reliability_head 从 feature 输出 per-bit reliability，tau 是 global learnable per-bit threshold，hard_binary=sign(z_raw-tau)。

## 4. 初始化和 Z0 复现

feature_extractor_located: True

original_hash_head_located: True

residual_adapter_zero_initialized: True

alpha_init_value: 0.001

tau_initialized_zero: True

reliability_initialized_from_prior: True

R0 reproduced: True

Z0 reproduced: True

Z0 bit_flip_vs_R0: 0.0

Z0 z_cosine_mean_vs_R0: 1.0

## 5. Reliability 是否真正学习

best reliability_quality_corr: 0.9999999994556351

best reliability_ctm_weight_corr: 0.028682122294068867

best reliability_selected_mean: 0.8611573576698959

reliability_learning_success_available: True

reliability_collapse_observed: False

F5_reliability_no_supervision best checkpoint: batch15

F5 reliability_quality_corr: 0.9999999994556351

F5 weighted_hamming_gap: 0.289138270535183

解释：V2 reliability head 没有 collapse，且 prior 对齐非常稳定；但 F5 no-supervision 与 supervised 组几乎一致，说明本轮主要证明了 reliability prior/weighting 的稳定接入，还不能证明 feature-conditioned reliability 已经独立学到新排序。

## 6. Residual adapter 是否有效且稳定

best delta_z_abs_mean: 5.922899129145382e-05

best delta_z_abs_max: 0.0003224663087166846

best z_shift_abs_mean: 5.961556428708099e-08

best z_cosine_mean_vs_zbase: 0.9999999999884936

best bit_flip_vs_R0: 1.220703125e-05

delta_stable: True

## 7. Tau 是否稳定

best tau_abs_mean: 2.0653729239387877e-06

best tau_abs_max: 6.471494543802692e-06

best tau_selected_abs_mean: 2.067175534231809e-06

recommend_disable_tau: False

## 8. Recomputed CTM probe

best frozen_ctm_stolen_key_eer: 0.07283743842364532

best recomputed_ctm_stolen_key_eer: 0.07283743842364532

recomputed_ctm_promising_available: False

recommend_recomputed_ctm_followup: False

## 9. BQ-CT 性能

best full1024_gate_eer: 0.07816091954022988

best allpairs_eer: 0.0927801724137931

best overlap_proxy: 0.056689453124999956

best weighted_hamming_gap: 0.2891384045056959

best selected_bit_quality_gap: 0.4366122827879672

best unknown_key_eer: 0.0

best revocation: 0.4090269973874092

## 10. 与 V1 和 loss-only 方法对比

main CTM frozen EER guardrail: 0.07289326765188835

BinaryHead-v1 best CTM EER: 0.07283743842364532

CTM-aware retrain v3 deploy repair CTM EER: 0.0726912972085385

BinaryHead-v2 best frozen CTM EER: 0.07283743842364532

是否超过 BinaryHead-v1: False

是否超过 CTM-aware v3 deploy point: False

## 11. Candidate selection

best candidate: F4_residual_tau_reliability / batch15

role: feature_head_deploy_candidate

feature_head_strong_candidate: False

feature_head_deploy_candidate: True

recomputed_ctm_promising: False

reliability_learning_success_no_eer_gain: True

tau_unstable: False

delta_unstable: False

reliability_collapse: False

## 12. 结论与下一步

recommend_binary_head_v3: True

recommend_stop_binary_head: False

recommend_disable_tau: False

recommend_disable_residual_adapter: False

recommend_recomputed_ctm_followup: False

recommend_integrate_to_paper_analysis: True

R0/Z0 复现结果为 R0=True, Z0=True。 feature-level head 接入状态为 feature_extractor=True, original_hash_head=True。 residual adapter 稳定性为 True，best delta_z_abs_mean=5.922899129145382e-05。 reliability 可用性状态为 True，best reliability_quality_corr=0.9999999994556351；但 F5 no-supervision 未显示明显新排序，当前更应解释为 prior 稳定接入而非自主学到新的 bit ranking。 tau 稳定性为 True，best tau_abs_mean=2.0653729239387877e-06。 deploy candidate 可用状态为 True，strong candidate 可用状态为 False。 是否超过 BinaryHead-v1: False。 是否超过 CTM-aware v3 deploy point: False。 recomputed CTM 潜力状态为 False。 下一步建议 BinaryHead-v3=True，disable_tau=False，disable_residual_adapter=False。
