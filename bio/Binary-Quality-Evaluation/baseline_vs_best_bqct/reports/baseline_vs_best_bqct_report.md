# Baseline vs Best CTM BQ-CT Report

## 1. 目的

本报告使用新设计的 BQ-CT（Binary Quality Evaluation for Cancelable Templates）体系，对 `Raw 1024-bit Hard-binary Baseline` 和 `Reliability-aware Chaotic CTM` 做第一次成体系审计。  
本阶段不训练模型，不提出新二值化方法，也不修改任何旧结果；它只建立新的二值化质量评价标准，并用当前 baseline 与最终 best CTM 做验证。

## 2. 为什么需要新的 BQ-CT 评价体系

只看 EER 不足以评价可取消模板中的二值化质量，原因至少有六点。  
第一，EER 只能说明最终认证错误率，却不能解释二值码本身是否稳定。  
第二，EER 看不到 unknown-key security，而这恰恰是 protected-template 场景里的核心风险。  
第三，EER 看不到 revocation / unlinkability，因此无法判断模板是否真的“可取消”。  
第四，EER 看不到 bit 是否贴近 sign 边界，无法衡量 near-zero logits 带来的二值不确定性。  
第五，EER 看不到 CTM selected bits 是否真的是优质 bit，因此无法解释 protected-template 改进从哪里来。  
第六，低 EER 可能来自结构性漂移，而不是来自可部署、可解释的二值化质量提升。

当前实验已经给出了几个反例，说明单一 EER 会误导结论。  
`Low-EER Post-processing Variant` 的 stolen-key EER 只有 `6.960%`，看起来最好，但 unknown-key EER 达到 `0.228%`，bit flip 也达到 `8.259%`，因此它不是最终候选。  
`Stable Freeze-BN Refinement` 的 stolen-key EER 为 `7.266%`，比主 CTM 更低，但 overlap 为 `0.057666`，高于 baseline 的 `0.056689`，因此没有通过完整 guardrail。  
`Light Tail-ranking Refinement` 把 overlap 改善到 `0.055762`，但 stolen-key EER 为 `7.297%`，略差于主 CTM 的 `7.289%`。  
`Reliability-aware Chaotic CTM` 不是每一个单项都最优，但它把 stolen-key、unknown-key、revocation、bit drift 和 deploy feasibility 一起守住了，因此它才是当前 deploy-quality 解。

因此需要 BQ-CT。  
BQ-CT 不再用单一 EER 裁决二值化质量，而是同时看 authentication、binary stability、binarization confidence、bit information quality、protected-template security、CTM compatibility 六个维度，并在最后给出 safe feasible / deploy feasible / BQ-CT role。

## 3. BQ-CT 指标体系

1. Authentication discriminability  
作用：评价 raw binary code 和 protected template 的认证能力。  
包含：`full1024_gate_eer`、`allpairs_eer`、`stolen_key_eer`、`genuine_p95`、`impostor_p5`、`overlap_proxy`。

2. Binary stability  
作用：评价 sign 二值结构是否稳定、是否出现结构漂移。  
包含：`bit_flip_vs_baseline`、`high_conf_bit_flip_vs_baseline`、`genuine_flip_mean`、`selected_bit_flip`、`selected_bit_drift`。

3. Binarization confidence  
作用：评价 raw logits 是否远离 sign 边界。  
包含：`near_zero_ratio_010`、`abs_z_mean`、`selected_bit_near_zero_ratio_010`。

4. Bit information quality  
作用：评价 bit 是否均衡、是否有信息量。  
包含：`bit_balance_deviation_mean`、`bit_entropy_mean`、`effective_bit_count`。

5. Protected-template security  
作用：评价 wrong-key 风险、部署阈值风险和 revocation。  
包含：`unknown_key_eer`、`fixed_unknown_far`、`revocation`。

6. CTM compatibility  
作用：评价 raw bits 是否适合被 reliability-aware CTM 选位，并是否能被 weighted Hamming 转化为最终判别优势。  
包含：`selected_bit_quality_gap`、`selected_bit_genuine_flip`、`selected_bit_impostor_diff`、`weighted_hamming_gap`。

说明：本报告里 global raw confidence / entropy 等指标使用 test split；selected-bit quality 诊断使用 train-only selector-quality split，因为 Final D4 的 reliability 估计本身就是 train-only。

## 4. Baseline 定义与指标

Raw baseline 的定义是：`z -> sign(z) -> 1024-bit hard-binary template`。  
它不使用 CTM 选位，不使用 weighted Hamming，也不引入任何后处理或微调。  
因此它是 BQ-CT 中的原始二值化参照，而不是最终 protected CTM 方法。

| Metric | Value | Meaning |
| --- | --- | --- |
| full1024_gate_eer | 0.07816091954022988 | Raw gate authentication error |
| allpairs_eer | 0.0927801724137931 | Dense raw-pair authentication error |
| overlap_proxy | 0.056689453124999956 | Raw tail overlap proxy |
| near_zero_ratio_010_test | 0.19082438151041667 | Boundary-near raw logits on test |
| bit_entropy_mean_test | 0.9363513523488498 | Raw binary information density on test |
| quality_gap_mean | 0.435217057890221 | Global all-bit selector-quality gap on train |
| unknown_key_eer | 0.0 | Diagnostic protected-security reference |
| revocation | 0.4090270671248436 | Diagnostic cancelability reference |

这里有两个要点。  
第一，baseline 的 raw 认证能力是明确的：`full1024 gate EER = 0.07816091954022988`，`all-pairs EER = 0.0927801724137931`，`overlap = 0.056689453124999956`。  
第二，baseline 的 unknown / revocation 只能作为诊断性 protected reference 读取，而不能把 raw baseline 直接当作最终 deploy method。

## 5. Best CTM 定义与指标

Reliability-aware Chaotic CTM 的定义是：`raw hard bits + train-only reliability-aware chaotic selected bits + confidence-weighted Hamming`。  
它不改变原始 z，也不改变全局 hard bits；它的改进来自 selected-bit 子集与 matching stage。

| Metric | Value | Meaning |
| --- | --- | --- |
| stolen_key_eer | 0.07289326765188835 | Final protected-template authentication error |
| unknown_key_eer | 0.0 | Wrong-key security risk |
| fixed_unknown_far | 0.0 | Wrong-key FAR at deployment threshold |
| revocation | 0.4090328508615494 | Cancelability / unlinkability |
| selected_bit_quality_gap | 0.43661274332468797 | Selector-quality gap on selected bits |
| selected_bit_near_zero_ratio_010 | 0.05143232873987268 | Boundary-near rate on selected bits |
| weighted_hamming_gap | 0.28913826622068883 | Confidence-weighted matching margin |
| deploy_feasible | true | Final deployment decision |

这里最关键的解释有三点。  
第一，best CTM 的 `full1024_gate_eer`、`allpairs_eer`、`overlap_proxy` 与 baseline 对齐，因为它继承了 raw global bits。  
第二，它真正改善的是 protected-template 认证：`stolen_key_eer = 0.07289326765188835`，优于 baseline 的 raw reference。  
第三，weighted Hamming 是实质性增益来源之一。Final D4 中 `ctm_unweighted_gap = 0.206857`，而 `ctm_weighted_gap = 0.289138`；对应 EER 也从 `ctm_unweighted_eer = 0.075570` 改善到 `ctm_weighted_eer = 0.072893`。这说明 best CTM 的优势不仅来自“选了哪些 bits”，也来自“如何给 selected bits 加权匹配”。

## 6. Global vs Selected Bit Quality

这一部分的目标不是比较 baseline 和 best 是否改写了全局 bits，而是检验 best CTM 的 selected bits 是否真的比 global average 更适合做 CTM。  
我们采用 train-only selector-quality split，因为 Final D4 的 reliability 估计也是 train-only。

| Metric | Global all bits | Selected bits | Interpretation |
| --- | --- | --- | --- |
| genuine_flip_rate | 0.05073730716106256 | 0.04443850538225226 | selected bits are more stable than the global average |
| impostor_diff_rate | 0.48595436505128353 | 0.4810512487069401 | selected bits give up some raw impostor separation to favor other CTM objectives |
| quality_gap | 0.435217057890221 | 0.43661274332468797 | reliability-aware selection improves the stability-discriminability tradeoff |
| near_zero_ratio_010 | 0.05778547014508928 | 0.05143232873987268 | selected bits stay farther from the sign boundary than the global average |
| bit_entropy | 0.9658510401247529 | 0.9571507526279581 | selected bits are not chosen to maximize entropy; the selector prioritizes reliability instead |
| balance_deviation | 0.06059250604538691 | 0.06755349301938658 | selected bits are not chosen to minimize balance deviation; the selector prioritizes reliability instead |

从这里可以看出，selected bits 的优势主要来自稳定性和边界裕量。  
`genuine_flip_rate` 从 global 的 `0.050737` 降到 selected 的 `0.044439`，说明可靠性选位确实更偏向稳定 bit。  
`near_zero_ratio_010` 也从 `0.057785` 降到 `0.051432`，说明 selected bits 更远离 sign 边界。  
`quality_gap` 从 `0.435217` 提升到 `0.436613`，幅度不大，但方向正确，说明 train-only reliability-aware selection 不是随意取位。  
同时也要诚实地看到，selected bits 并不是在所有信息量指标上都更好：它们的 entropy 和 balance 并不比 global average 更优。  
这恰恰说明 best CTM 的优势不是来自“把所有统计量都推到更优”，而是来自更聚焦的稳定性 / 置信度取舍，再叠加 weighted Hamming 把这种取舍转化为最终 protected-template 判别力。

## 7. Baseline vs Best 对比结论

baseline 提供的是原始二值码质量参照。  
best CTM 在不改变 raw bits 的情况下，把 protected-template stolen-key EER 从 baseline raw reference 的 `0.07816091954022988` 改善到了 `0.07289326765188835`。  
同时，best CTM 保持 `unknown_key_eer = 0.0`、`fixed_unknown_far = 0.0`、`revocation = 0.4090328508615494`，因此它不是单纯“低 EER”，而是完整 guardrail 下的 deploy-quality 解。

| Dimension | Baseline status | Best CTM status | Conclusion |
| --- | --- | --- | --- |
| Authentication discriminability | raw_reference | protected_improved | best CTM improves protected stolen-key authentication while leaving the raw global binary space unchanged. |
| Binary stability | self_reference_zero_drift | zero_drift | best CTM has zero structural drift because it does not alter the raw binary codes. |
| Binarization confidence | global_reference | selected_margin_better | global confidence is inherited from the raw baseline, while selected-bit confidence tests whether CTM avoids boundary-near bits. |
| Bit information quality | global_information_reference | inherited_global_information | bit information quality is mostly a property of the raw binary code; CTM exploits it but does not rewrite it. |
| Protected-template security | reference_only | security_guardrail_passed | protected-template security cannot be inferred from raw EER alone; best CTM passes the current security audit. |
| CTM compatibility | latent_selector_compatibility | activated_ctm_compatibility | selected bits and weighted Hamming together explain why the best CTM outperforms the raw reference in protected mode. |
| Final decision | raw_reference_baseline | deploy_quality | raw baseline is a reference; Reliability-aware Chaotic CTM is deploy-quality. |

## 8. BQ-CT 对后续二值化优化的意义

后续如果尝试新的二值化方式，例如 `STE hard sign`、`margin-aware binarization`、`adaptive threshold`、`Gumbel / stochastic binarization`、`quantization head`，就不能只看 EER。  
新的方法至少要同时和 baseline / best CTM 比较：`stolen-key EER`、`unknown-key EER`、`fixed unknown FAR`、`revocation`、`overlap`、`bit flip`、`near_zero_ratio_010`、`bit_entropy_mean`、`selected_bit_quality_gap`、`weighted_hamming_gap`、`Pareto role`。  
最终还要判断它是否进入 `safe feasible frontier`，以及是否成为新的 `deploy feasible candidate`。  
换句话说，BQ-CT 把“新的二值化是否更好”从一个单数字问题，升级成了“认证、安全、稳定、置信度、信息量和 CTM 兼容性是否一起更好”的系统问题。

## 9. 总结

BQ-CT 将二值化质量评价从单一 EER 扩展为认证、安全、稳定、置信度、信息量和 CTM 兼容性的多维评价框架；在当前实验中，Raw baseline 是参照，Reliability-aware Chaotic CTM 是 deploy-quality 方法。
