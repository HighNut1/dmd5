# CTM-Aware Proxy-Guided Distillation v1 Report

## 1. 目的

本阶段不是 Joint Retrain v3，也不是 BinaryHead-v4，而是用 V1 proxy best 作为 teacher，引导真实图像级模型学习更优二值表示方向。

## 2. 为什么需要 proxy-guided distillation

V1 proxy 有 0.0654328 的明显上界信号，但 V2 real training 只到约 0.0728106，说明真实模型仅靠 CTM loss 不容易找到 proxy 暗示的方向。

## 3. Teacher audit

- teacher loaded: True
- teacher group/checkpoint: J2_layer4_fixed_mask / epoch4
- alignment pass: True
- train/test coverage: 1.0 / 1.0
- teacher CTM EER from V1: 0.06543277914614123

## 4. R0/Z0 复现

- R0 reproduced: True
- Z0 reproduced: True
- Z0 strict bit flip pass: False
- Z0 test bit flip: 3.255208333333333e-05

## 5. D1 head-only distillation

D1 checkpoint 数: 3。用于检查仅 hash/binary head 是否能拟合 teacher。

## 6. D2 layer4 + head distillation

D2 checkpoint 数: 5。这是主力 teacher 蒸馏组，关注 teacher_delta_cosine_test 和 sign_match_rate。

## 7. D3 distillation + CTM + geometry

D3 checkpoint 数: 5。用于检查 teacher fit 是否能转化为 CTM 改善并守住 geometry guardrail。

## 8. D4 security fine-tune

D4 checkpoint 数: 2。用于检查 wrong-key/security 收口。

## 9. Teacher fit vs CTM performance

best teacher_delta_cosine_test=0.3436241149902344，teacher_sign_match_rate=0.9951985677083334，best CTM=0.07341269841269842。

## 10. 与之前结果对比

- main CTM: 0.07289326765188835
- CTM-aware retrain v3: 0.0726912972085385
- BinaryHead-v3 recomputed: 0.07275862068965516
- Joint v1 proxy: 0.06543277914614123
- Joint v2 real: 0.07281061850027366
- proxy-guided distillation best: 0.07341269841269842

exceeds main CTM: False；exceeds CTM-aware retrain v3: False；exceeds Joint v2 real: False；approaches V1 proxy: False。

## 11. 结论与下一步

- recommend_proxy_distillation_v2: true
- recommend_guardrail_finetune: true
- recommend_stop_binary_optimization: false
- recommend_integrate_to_paper_analysis: true

teacher 已加载并按 image path 对齐，train/test coverage 分别为 1.0 和 1.0。本阶段是真实图像级训练，proxy_only=false，真实模型只从 aligned checkpoint 初始化。R0/Z0 metric-level 复现为 True，strict bit flip pass 为 False。D1/D2 是否学到 teacher 主要看 teacher_delta_cosine 和 sign match，best teacher cosine=0.3436241149902344，sign match=0.9951985677083334。D3/D4 是否把 teacher fit 转成 CTM 提升主要看 best CTM=0.07341269841269842。它超过主 CTM=False，超过 CTM-aware retrain v3=False，超过 Joint v2 real=False。是否接近 V1 proxy=False。security_failure_observed=False，stability_failure_observed=False。如果 teacher cosine 有提升但 guardrail 失败，下一步只值得做很小范围的 distillation-v2/guardrail finetune；如果 teacher 也学不动，则二值化优化应收口。
