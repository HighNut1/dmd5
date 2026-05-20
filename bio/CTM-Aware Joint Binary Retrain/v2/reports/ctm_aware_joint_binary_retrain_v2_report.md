# CTM-Aware Joint Binary Retrain v2 Report

## 1. 目的

本阶段是 V1 proxy 的真实图像级验证，不是 BinaryHead-v4，也不是 aligned embedding proxy。V2 从 aligned checkpoint 初始化真实模型，用真实 dataloader forward/backward 训练 layer4 + hash/binary head，并从本目录真实 checkpoint 导出 embedding。

## 2. V1 proxy 信号回顾

V1 的 J2_layer4_fixed_mask / epoch4 给出约 0.0654328 的 proxy CTM EER，但它不是完整图像级反传。V2 因此重点检查这个信号是否能在真实模型训练中复现。

## 3. 图像级 dataloader 和模型包装

- real_image_training: True
- proxy_only: False
- real_dataloader_forward_backward: True
- train images: 3360
- test images: 240
- identity-balanced sampler: True
- layer4 located: True
- hash head located: True

## 4. R0/Z0 复现

- R0 reproduced: True
- Z0 reproduced: True
- Z0 strict bit flip pass: False
- Z0 test bit flip vs R0: 3.255208333333333e-05
- Z0 cosine mean vs R0: 1.0

## 5. G1 head-only fixed mask

G1 用真实图像级训练确认 head-only joint loss 是否稳定。它保存真实 checkpoint，并记录 head_grad_nonzero。

## 6. G2/G3 layer4 fixed mask

G2 是 conservative layer4 版本，G3 是对应 V1 J2 的主力组。G3 checkpoint 数: 5。best 当前来自 `G3_layer4_fixed_mask_main` / `epoch2`，说明真实训练是否复现 proxy 方向要看 best CTM 是否接近 0.0654328。

## 7. G4 alternating mask

G4 checkpoint 数: 6。dynamic mask update available: True。mask overlap 和 weighted gap 已写入 `results/mask_update_history.csv`。

## 8. G5 key security fine-tune

G5 checkpoint 数: 2。unknown/revocation/bit flip 结果写入 `results/protected_security_eval.csv` 和 summary。

## 9. 主要性能

- best frozen CTM EER: 0.07281061850027366
- best recomputed CTM EER: 0.07281061850027366
- best gate EER: 0.07875359195402298
- best allpairs EER: 0.09385775862068965
- best overlap: 0.05776367187499987
- best unknown: 1.3683634373289546e-05
- best revocation: 0.4074690503378709
- best bit flip: 0.0060546875
- best weighted gap: 0.20268964767456055
- best selected quality gap: 0.2052728682756424

## 10. 与之前结果对比

- main CTM: 0.07289326765188835
- CTM-aware retrain v3: 0.0726912972085385
- BinaryHead-v3 recomputed: 0.07275862068965516
- Joint v1 proxy: 0.06543277914614123
- Joint v2 real best: 0.07281061850027366

exceeds main CTM: True；exceeds CTM-aware retrain v3: False；approaches Joint v1 proxy: False。

## 11. 结论与下一步

- recommend_joint_retrain_v3: false
- recommend_guardrail_finetune: false
- recommend_stop_binary_optimization: false
- recommend_integrate_to_paper_analysis: true

V2 已经使用真实图像级 dataloader 进行 forward/backward，proxy_only=false，导出的 embedding 来自本目录保存的真实 checkpoint。R0 读取旧 baseline 结果通过，Z0 在 gate/allpairs/overlap 和 cosine 层面复现，但严格 bit_flip<=1e-6 受到浮点路径影响，实际 test bit flip 为 3.2552083e-05。dataloader 构建成功，训练集 3360 张图像，identity-balanced sampler 可用。模型 wrapper 成功定位 hash head，layer4 located=True，真实训练日志记录了 layer4/head grad 是否非零。G2/G3 的结果用于验证 V1 proxy 方向，当前 best 为 G3_layer4_fixed_mask_main / epoch2，角色为 ctm_improved_but_geometry_failed。best recomputed CTM EER 为 0.07281061850027366，超过主 CTM=True。它超过 CTM-aware retrain v3=False，超过 BinaryHead-v3 recomputed=False。是否接近 V1 proxy 的 0.0654328 取决于 approaches_joint_v1_proxy=False。安全侧 security_failure_observed=False，稳定侧 stability_failure_observed=True。如果 best 是 strict/moderate/strong real success，建议继续 Joint Retrain v3 做更长周期和更完整 100-seed CTM 评估；如果只是 repairable，则先做 guardrail fine-tune。如果真实图像级结果无法接近 V1 proxy，则应把 V1 视为 embedding-level 上界信号，而不是直接论文 deploy 结论。

## Role counts

{
  "r0_reference": 1,
  "not_candidate": 17,
  "ctm_improved_but_geometry_failed": 2
}
