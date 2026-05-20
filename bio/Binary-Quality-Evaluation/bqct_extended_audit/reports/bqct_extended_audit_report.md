# BQ-CT Extended Audit Report

## 1. 目的

本报告的目标不是训练新模型，也不是重新评估 checkpoint，而是把当前所有关键方法统一放进 BQ-CT 框架下，给出一张面向可取消模板的二值化质量总表。这个阶段只做只读读取、结果聚合、角色分配、guardrail 判断与解释性整理，不修改旧实验目录，也不引入新的二值化方法。

## 2. 为什么不能只看 EER

只看 EER 不足以评价可取消模板中的二值化质量，原因至少有六点。第一，EER 只告诉我们最终认证错误率，却不解释二值码本身是否稳定。第二，EER 不能反映 unknown-key security，因此它看不到错误 key 下 protected template 是否会失守。第三，EER 不能反映 revocation 或 unlinkability，而这是可取消模板必须承担的安全目标。第四，EER 不能反映 bit drift，高认证分数完全可能来自对原始二值结构的大幅扰动。第五，EER 不能反映 logit 是否靠近 sign 边界，所以它看不到 near-zero bits 带来的二值化不确定性。第六，EER 不能说明 CTM selected bits 是否真的是高质量子集，也不能解释 weighted Hamming 是否提供了匹配阶段的额外收益。

当前实验里，PostLow 是最典型的反例。它的 stolen-key EER 最低，但 unknown-key EER 约为 0.002284，明显高于 0.001 guardrail，而且 bit flip 达到 0.082593，同时 gate、all-pairs 与 overlap 也都更差。FreezeBN/A 则说明 CTM EER 可以压得更低，但 overlap 仍未过线。Rank+Imp/B 说明 overlap 可以更好，但 protected CTM EER 会略退。Main CTM 不是所有单项都最优，但它是当前唯一同时通过完整 guardrail 的 deploy-quality 解。因此，如果继续只看 EER，就会把 PostLow 误判成“最好”，而错过真正可部署的方案。

## 3. BQ-CT 指标体系

1. Authentication discriminability：用于评价原始二值空间与 protected template 的认证能力，主要看 full1024 gate EER、all-pairs EER、stolen-key EER、genuine p95、impostor p5 和 overlap proxy。
2. Binary stability：用于评价 sign 二值结构是否稳定，主要看 bit flip、high-confidence bit flip、genuine flip mean、selected-bit flip 和 selected-bit drift。
3. Binarization confidence：用于评价 logit 是否远离 sign 边界，主要看 near-zero ratio、selected-bit near-zero ratio 与 abs_z_mean。
4. Bit information quality：用于评价 bit 是否均衡且有信息量，主要看 bit balance deviation、bit entropy 与 effective bit count。
5. Protected-template security：用于评价错误 key 风险与可撤销性，主要看 unknown-key EER、fixed unknown FAR 与 revocation。
6. CTM compatibility：用于评价二值码是否适合 reliability-aware selection 与 weighted Hamming，主要看 selected-bit quality gap、selected-bit genuine flip、selected-bit impostor diff、weighted Hamming gap、global quality gap 与 impostor diff。
7. Final decision：用于把多维指标转化成角色判断，主要看 safe_feasible、deploy_feasible 与 bqct_role。

需要额外说明的是，selected-bit 细粒度指标目前只在 raw baseline 与 Main CTM 的 baseline-vs-best 审计中直接可用；对其他历史方法，本轮扩展审计按要求保留 `NaN`，避免把“缺失”误写成 0。当前缺失 selected-bit 直读指标的方法包括：Low-EER Post-processing Variant, Stable Freeze-BN Refinement, Light Tail-ranking Refinement, Interpolated Refinement Point α=0.4, Interpolated Refinement Point α=0.5, Ultra-light Tail Refinement, Trainable Protected Template Variant。

## 4. 纳入审计的方法

本轮统一纳入以下九个关键方法：

| Method | Role | Stolen-key EER | Unknown-key EER | Revocation | Bit flip | Deploy |
| --- | --- | --- | --- | --- | --- | --- |
| Raw 1024-bit Hard-binary Baseline | raw_reference_baseline | 0.078161 | 0.000000 | 0.409027 | 0.000000 | False |
| Reliability-aware Chaotic CTM | deploy_quality | 0.072893 | 0.000000 | 0.409033 | 0.000000 | True |
| Low-EER Post-processing Variant | low_eer_but_unstable | 0.069599 | 0.002284 | 0.412306 | 0.082593 | False |
| Stable Freeze-BN Refinement | ctm_favorable_safe_frontier | 0.072663 | 0.000000 | 0.409105 | 0.009090 | False |
| Light Tail-ranking Refinement | overlap_favorable_safe_frontier | 0.072969 | 0.000000 | 0.409106 | 0.010018 | False |
| Interpolated Refinement Point α=0.4 | interpolation_tradeoff | 0.072878 | 0.000000 | 0.409104 | 0.009440 | False |
| Interpolated Refinement Point α=0.5 | interpolation_tradeoff | 0.072823 | 0.000000 | 0.409105 | 0.009587 | False |
| Ultra-light Tail Refinement | ctm_favorable_tradeoff | 0.072668 | 0.000000 | 0.409104 | 0.009204 | False |
| Trainable Protected Template Variant | high_revocation_low_auth | 0.110805 | 0.000000 | 0.468791 | N/A | False |

## 5. 关键结果总览

Main CTM 的角色是 `deploy_quality`，它仍然是当前唯一 deploy-feasible 的方法。PostLow 的角色是 `low_eer_but_unstable`，它证明更低的 protected EER 可能伴随更高的 unknown risk 与结构漂移。FreezeBN/A 是 `ctm_favorable_safe_frontier`，更偏向压低 CTM EER；Rank+Imp/B 是 `overlap_favorable_safe_frontier`，更偏向压低 overlap。Mix40、Mix50 与 Ultra-light Tail 都属于 tradeoff 证据点，说明二维投影改善不等于完整 deploy。Trainable Protected Template Variant 属于 `high_revocation_low_auth`，它说明 revocation 高并不自动等于最终方法。

从 ranking 来看，当前结论如下：

| Rank | Method | Role | Main strength | Why not final |
| --- | --- | --- | --- | --- |
| 1 | Reliability-aware Chaotic CTM | deploy_quality | 唯一同时通过 authentication、security、stability 与 deploy guardrail。 | N/A |
| 2 | Stable Freeze-BN Refinement | ctm_favorable_safe_frontier | CTM stolen-key EER 更低，all-pairs 也更好，并且安全指标通过。 | overlap 与 gate 没有同时过完整部署门槛。 |
| 3 | Light Tail-ranking Refinement | overlap_favorable_safe_frontier | overlap 优于 baseline，gate 追平 baseline，并且安全指标通过。 | CTM authentication 略差于主方案，未通过完整 deploy guardrail。 |
| 4 | Interpolated Refinement Point α=0.5 | interpolation_tradeoff | overlap 好于 baseline，all-pairs 追平 baseline，stolen-key 也很低。 | gate guardrail 仍未通过。 |
| 5 | Interpolated Refinement Point α=0.4 | interpolation_tradeoff | stolen-key EER、all-pairs 和部分 tradeoff 投影接近 deploy 边界。 | gate 失败导致完整 deploy 不成立。 |
| 6 | Ultra-light Tail Refinement | ctm_favorable_tradeoff | CTM stolen-key EER 更低，gate 与 all-pairs 也有改善。 | overlap guardrail 未通过。 |
| 7 | Low-EER Post-processing Variant | low_eer_but_unstable | stolen-key EER 是所有关键方法里最低的反例点。 | 安全与结构漂移双重失守，不可部署。 |
| 8 | Trainable Protected Template Variant | high_revocation_low_auth | revocation 很高，说明 protected transform 可以把可撤销性推高。 | authentication 不满足主线要求。 |
| 9 | Raw 1024-bit Hard-binary Baseline | raw_reference_baseline | gate、all-pairs、overlap 与 bit stability 的统一参照锚点。 | 它不是最终 protected-template pipeline。 |

## 6. 为什么 Main CTM 是最终方案

Main CTM 不一定在每个单项上都最优，但它是当前唯一同时满足完整 deploy guardrail 的方法。它的 stolen-key EER 为 0.072893，优于 raw baseline 的 0.078161。同时，它保持 unknown-key EER=0.000000、fixed unknown FAR=0.000000、revocation=0.409033，并且 bit flip 与 selected-bit drift 都为 0。它不改变 raw global bits，因此 gate、all-pairs、overlap、entropy 与 balance 继承 baseline；真正带来 protected-template 收益的关键，来自 reliability-aware selected bits 与 weighted Hamming gap=0.289138。配合 baseline-vs-best 审计中的 global-vs-selected 对比，我们还能看到 selected-bit quality gap 从 0.435217057890221 提升到 0.43661274332468797，selected-bit near-zero ratio 也低于 global all bits，这说明 Main CTM 的优势确实来自“更合适的位子集 + 更合适的匹配规则”，而不是改坏 raw bits 之后侥幸得到的更低 EER。

## 7. 为什么 PostLow 不是最终方案

PostLow 的 stolen-key EER 最低，这是它容易误导结论的地方。但它的 unknown-key EER 为 0.002284，已经超过 0.001 guardrail，而且 unknown audit 的 bootstrap CI 也持续落在风险区间附近。虽然它的 fixed unknown FAR 仍然是 0，但这并不等于它已经安全，因为 fixed-threshold FAR 只覆盖部署阈值处的一种观察方式，不能替代 unknown-key EER 与 bootstrap 风险判断。更关键的是，PostLow 的 bit flip 达到 0.082593，远高于当前 bit stability guardrail，同时 raw gate、all-pairs 与 overlap 都更差。这说明它的低 EER 很可能来自对二值结构的强扰动，而不是来自更健康的二值化质量。因此它必须保留为 “low-EER but unsafe” 反例，而不是最终 deploy candidate。

## 8. RawBinary / Tail-v2 的意义

FreezeBN/A、Rank+Imp/B、Mix40、Mix50 与 Ultra-light Tail 都没有产出新的 deploy candidate，但它们非常重要，因为它们共同证明了 RawBinary refinement 存在清晰的 overlap-vs-CTM Pareto tradeoff。FreezeBN/A 把 protected CTM EER 压得更低，但 overlap 变差。Rank+Imp/B 则把 overlap 压得更好，但 CTM EER 略差于 Main CTM。Mix40 和 Mix50 进一步说明，只要 gate 没过 baseline guardrail，即便某些二维投影进入有利区域，也不能称为 deploy。Ultra-light Tail 则说明继续做更轻量的小修补，仍然只会产生 tradeoff 点，而不会跨过 deploy 边界。这也是为什么 Pareto V1.2 与 Tail-v2 审计都明确给出 `recommend_stop_tail_refine=true`，本轮不建议继续 Tail-v3。

## 9. BQ-CT 对后续二值化优化的指导

后续如果尝试新的二值化方式，例如 STE hard sign、margin-aware binarization、adaptive threshold、Gumbel 或 stochastic binarization、quantization head，都不能只和 baseline 比一个 EER。新的方法至少要同时与 raw baseline 和 Main CTM 比较以下指标：EER、unknown-key EER、fixed unknown FAR、revocation、overlap、bit flip、near-zero ratio、bit entropy、selected-bit quality gap、weighted Hamming gap 和最终 Pareto role。之后还要判断它是否进入 safe feasible frontier，以及它能否真正成为 deploy feasible candidate。换句话说，BQ-CT 的目标不是找“某个单项最小值”，而是要求新方法在认证、安全、稳定、置信度、信息量和 CTM 兼容性之间同时给出可解释的平衡。

## 10. 结论

BQ-CT 把二值化质量评价从单一 EER 扩展成了认证、安全、稳定、置信度、信息量和 CTM 兼容性的多维框架。当前 Main CTM 是 deploy-quality，PostLow 是不能只看 EER 的反例，RawBinary refinement 则提供了 overlap-vs-CTM tradeoff 的实证证据。因此，后续新的二值化方法必须在这套框架下与 raw baseline 和 Main CTM 同时比较，而不是继续只追单一 EER。
