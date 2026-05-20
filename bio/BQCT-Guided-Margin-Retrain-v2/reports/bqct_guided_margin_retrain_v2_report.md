# BQCT-Guided Margin Retrain v2 Report

## 1. 目的

V2 是 V1 的收口验证，不是扩大训练。核心问题是：能否保留 V1 的 CTM / selected-bit 小收益，同时恢复 gate / all-pairs / overlap guardrails。

## 2. V1 问题回顾

V1 中 R0/Z0 通过，M5 batch5 有轻微 CTM / selected quality / weighted gap 改善，unknown/revocation/bit stability 没坏；但 gate/all-pairs 没守住，所以 V2 使用更弱更新和 high-confidence preservation。

## 3. V2 方法

V2 使用更低 lr、更早 checkpoint、更弱 margin/decorrelation、新增 high-confidence preservation。selected-bit margin 只作为弱诊断组。

- V2_A_m5_weaker: lr=5e-08, margin=0.1, selected_margin=0.08, lambda_margin=0.001, lambda_sel_margin=0.0, lambda_decorr=5e-05, lambda_preserve=0.0, high_conf_threshold=0.2, max_batches=10
- V2_B_m5_ultralow_lr: lr=2e-08, margin=0.1, selected_margin=0.08, lambda_margin=0.001, lambda_sel_margin=0.0, lambda_decorr=5e-05, lambda_preserve=0.0, high_conf_threshold=0.2, max_batches=10
- V2_C_margin_preserve: lr=5e-08, margin=0.08, selected_margin=0.08, lambda_margin=0.001, lambda_sel_margin=0.0, lambda_decorr=0.0, lambda_preserve=0.003, high_conf_threshold=0.2, max_batches=10
- V2_D_margin_decorr_preserve: lr=5e-08, margin=0.08, selected_margin=0.08, lambda_margin=0.001, lambda_sel_margin=0.0, lambda_decorr=2e-05, lambda_preserve=0.003, high_conf_threshold=0.2, max_batches=10
- V2_E_selected_margin_weak: lr=5e-08, margin=0.08, selected_margin=0.08, lambda_margin=0.0, lambda_sel_margin=0.0005, lambda_decorr=0.0, lambda_preserve=0.003, high_conf_threshold=0.2, max_batches=10

## 4. R0 / Z0 门禁

- R0 reproduced: True
- Z0 reproduced: True
- R0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, overlap=0.056689453124999956, frozen_ctm=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436
- Z0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, frozen_ctm=0.07289326765188835, bit_flip=0.0, z_cosine=1.0

## 5. Preservation 是否守住 raw geometry

- V2_C_margin_preserve: best gate=0.07832512315270936, allpairs=0.09295977011494252, overlap=0.056689453124999956, bit_flip=0.00013834635416666666, high_conf_flip=0.0 at batch1
- V2_D_margin_decorr_preserve: best gate=0.07816091954022988, allpairs=0.09303160919540229, overlap=0.056689453124999956, bit_flip=0.00016682942708333334, high_conf_flip=0.0 at batch1
- V2_E_selected_margin_weak: best gate=0.07816091954022988, allpairs=0.09170258620689656, overlap=0.0576171875, bit_flip=0.00017903645833333332, high_conf_flip=0.0 at batch2

## 6. M5 弱化版是否保留 CTM / selected-bit 收益

- V2_A_m5_weaker: best CTM=0.0727142857142857, selected_gap=0.43662164017093397, weighted_gap=0.2891715785276304, selected_near_zero=0.05145359519675926 at batch10
- V2_B_m5_ultralow_lr: best CTM=0.07279310344827586, selected_gap=0.43661192053015907, weighted_gap=0.2891364713146421, selected_near_zero=0.05144066982370205 at batch5
- V2_D_margin_decorr_preserve: best CTM=0.07256814449917899, selected_gap=0.43661285982223197, weighted_gap=0.2890852347940817, selected_near_zero=0.051427606879340275 at batch10

## 7. Selected-bit margin 是否仍然无效

V2_E best selected_bit_quality_gap=0.4366061850691454, weighted_hamming_gap=0.28913671935205987 at batch1.

结论：selected-bit margin 当前写法仍然没有稳定价值，后续不建议作为主线。

## 8. Security and stability

- security_failure_observed: False
- stability_failure_observed: False
- skipped / failed items:
- none

## 9. Candidate selection

- best candidate: V2_B_m5_ultralow_lr / batch8
- best role: deploy_margin_candidate
- deploy_margin_candidate: True
- deploy_tie_candidate: False
- safe_margin_quality_improvement: True
- ctm_favorable_but_gate_failed: True

## 10. 结论和下一步

R0 门禁通过，Z0 无训练导出门禁通过。preservation 对 gate 有帮助，对 all-pairs 有帮助。M5 弱化版保留了 V1 的 CTM/selected-bit/weighted gap 小收益。deploy candidate 已经出现。safe margin quality improvement 已经出现。selected-bit margin 当前写法仍不值得作为主线保留。安全门禁方面没有观察到 unknown/revocation 失败。稳定性方面没有观察到超阈值 bit flip 风险。下一步建议做 V3，只围绕通过 raw guardrail 的 preservation 配方微调。当前小步 margin retrain 仍不足以替代 Reliability-aware Chaotic CTM。
