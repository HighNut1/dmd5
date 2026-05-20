# CTM-Aware Binary Head v1 Report

## 1. 目的

本阶段是 model-level binary head 优化，不是继续 CTM-aware retrain v4。目标是在原 backbone 后显式引入 z_head、bit reliability head 和 learnable per-bit threshold，从结构上突破 loss-only 二值化优化的局部上限。

## 2. 为什么从 loss-only 转向 Binary Head

margin retrain 的提升很边际。CTM-aware v2 能提升 weighted gap，但会破坏 raw geometry。CTM-aware v3 修复了 gate/allpairs/overlap guardrail，但 weighted gap 收益基本消失。因此本阶段把 z、reliability 和 threshold 解耦，让模型直接输出可部署二值模板需要的中间量。

## 3. 模型结构

Binary Head 包含 z_head、reliability_head 和 global per-bit threshold tau。输出定义为 soft_binary=tanh(beta*(z-tau))，hard_binary=sign(z-tau)，其中 beta 固定为 1.0，tau_i=tau_max*tanh(tau_param_i)，tau_max=0.05。

## 4. 初始化和 Z0 复现

z_head_initialized_from_original: True

tau_initialized_zero: True

reliability_initialized_from_ctm_prior: True

R0 reproduced: True

Z0 reproduced: True

Z0 bit_flip_vs_R0: 0.0

Z0 z_cosine_mean_vs_R0: 1.0

## 5. Reliability head 是否有效

best reliability_quality_corr: 0.9999999994556351

best reliability_ctm_weight_corr: 0.028682122294068867

best reliability_selected_mean: 0.8611573576698959

best role: deploy_binary_head_candidate

## 6. Threshold 是否稳定

best tau_abs_mean: 2.065370967465637e-06

best tau_abs_max: 6.471457254519919e-06

best tau_selected_abs_mean: 2.067173527332569e-06

best bit_flip_vs_R0: 8.138020833333333e-06

## 7. BQ-CT 性能

best full1024_gate_eer: 0.07816091954022988

best allpairs_eer: 0.0927801724137931

best overlap_proxy: 0.056689453124999956

best frozen_ctm_stolen_key_eer: 0.07283743842364532

best recomputed_ctm_stolen_key_eer: 0.07281773399014778

best weighted_hamming_gap: 0.28913859791712043

best selected_bit_quality_gap: 0.4366117072657356

best unknown_key_eer: 0.0

best revocation: 0.4090270146727562

## 8. 与 loss-only 方法对比

main CTM frozen EER guardrail: 0.07289326765188835

margin V3 best CTM EER: 0.07283251231527092

CTM-aware retrain v3 deploy repair CTM EER: 0.0726912972085385

BinaryHead best frozen CTM EER: 0.07283743842364532

是否超过 CTM-aware v3 deploy point: False

## 9. Candidate selection

best candidate: B5_full_binary_head_light / batch15

role: deploy_binary_head_candidate

deploy_candidate_available: True

strong_candidate_available: False

reliability_success_available: True

tau_stable: True

reliability_collapse_observed: False

## 10. 结论与下一步

recommend_binary_head_v2: True

recommend_stop_binary_head: False

recommend_disable_tau: False

recommend_reliability_only_followup: False

recommend_integrate_to_paper_analysis: True

R0/Z0 复现结果为 R0=True, Z0=True。 新 Binary Head 的 z_head 无损初始化状态为 True，tau 初始化为零状态为 True。 reliability prior 可用状态为 True，best checkpoint 的 reliability_quality_corr=0.9999999994556351。 tau 稳定性判定为 True，best tau_abs_mean=2.065370967465637e-06，tau_abs_max=6.471457254519919e-06。 deploy candidate 可用状态为 True，strong candidate 可用状态为 False。 是否超过 CTM-aware v3 deploy point: False。 weighted gap 提升为 True，selected-bit quality 提升为 False。 安全失败观察为 False，稳定性失败观察为 False。 下一步建议 BinaryHead-v2=True，停止 BinaryHead=False。 建议 disable_tau=False，reliability-only followup=False，纳入论文分析=True。
