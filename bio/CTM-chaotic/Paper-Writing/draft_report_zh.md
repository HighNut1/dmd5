# 基于训练集位可靠性与混沌选位的指纹可取消二值模板保护方法阶段性报告

## 1. 研究背景与目标

原始复现任务来自多模态生物识别模板保护思路，但当前阶段已收敛到指纹单模态认证场景。围绕该问题，本文重点关注二值模板表示、混沌模板映射（chaotic template mapping, CTM）、stolen-key 攻击、unknown-key 攻击以及 revocation unlinkability 等指标之间的平衡关系。当前目标不是重训 backbone，也不是重新搜索参数，而是在不破坏安全指标约束的前提下，尽可能稳定地降低 protected-template 场景下的 stolen-key EER。

## 2. 基线与问题

现有 hard-binary 全长模板在 full1024 条件下的 EER 为 7.82%。在早期 protected CTM 方案中，stolen-key EER 长期停留在约 7.9% 至 8% 以上，说明仅依靠简单选位或随机映射难以带来稳定收益。KC-NCT 重测进一步表明，尽管其在 unlinkability 相关指标上可能更高，但认证性能明显受损，因此需要寻找一种更稳定、可解释、且可以在 train-only 约束下使用的模板保护优化方式。

## 3. 最终方法概述

最终主方案固定为 Final D4，其处理流程为：

`raw embedding -> hard sign binary -> train-only bit reliability -> stable_fixed_rank -> Chebyshev chaotic CTM selection -> confidence-weighted Hamming`

其中核心位可靠性打分为：

```text
score_i = 0.3 * rank(confidence_mean_i)
        + 0.7 * rank(genuine_stability_i)
```

其中，`confidence_mean` 反映第 `i` 个 bit 在训练集上的幅值置信度；`genuine_stability` 反映该 bit 在同类样本内部是否稳定。随后，Chebyshev chaos 在密钥条件下生成 selected-bit pattern，而 `stable_fixed_rank` 用于在 rank fusion 中消除 hidden index bias，避免旧版 current rank_fusion 借助 bit index 获得非语义性优势。最终匹配阶段采用 confidence-weighted Hamming，使高置信位在被选中后获得更合理的匹配权重。

## 4. 最终主结果

Final D4 在 `large_100` stolen-key 条件下的 EER 为 7.29%，unknown-key EER 为 0.00%，revocation unlinkability 为 `0.409`。相较 Random CTM，Final D4 的 stolen-key EER 相对下降约 `8.14%`；相较 A-best pure chaos，相对下降约 `6.63%`。相较 train confidence_mean 方案，Final D4 的 stolen-key EER 绝对下降约 `0.31` 个百分点；相较 R7，绝对下降约 `0.11` 个百分点。由此可见，当前收益主要表现为稳定的阶段性下降，而不是依靠不受控技巧得到的偶然结果。

## 5. 方法演进分析

方法演进可概括为如下顺序：Random CTM 7.93%，PRNG CTM 7.89%，A-best pure chaos 7.81%，Train confidence_mean 7.60%，R7 7.40%，Final D4 7.29%。这一序列说明：纯混沌选位相较随机基线已有小幅收益，但收益仍有限；当引入 train-only reliability 后，认证性能下降更明显；进一步将 confidence 与 genuine stability 融合后，效果优于单独使用 confidence；Deploy-Refine 阶段最终得到 D4，并在四个冻结 prefix 下均保持最优或近似最优表现。

## 6. 消融实验

### 6.1 KC-NCT 重测

KC-NCT 重测表明，该分支虽然可能带来更高的 unlinkability 指标，但 `stolen-key EER = 11.08%`，显著劣于 Final D4，因此不保留为 main scheme。

### 6.2 Chaos Selector 消融

Chaos selector 消融显示，Chebyshev chaotic selector 相比 random / PRNG 有一定收益，说明 key-dependent 混沌选位是有效的；但单纯 chaos 本身并不是主要提升来源，因为 A-best 与 Final D4 之间仍存在稳定差距。

### 6.3 Reliability 消融

Reliability 消融表明，train-only reliability 是主要收益来源，其中 genuine stability 对 stolen-key EER 的持续降低尤为关键。相比仅使用 train confidence_mean，hybrid reliability 在多个 prefix 下都给出更稳定的下降。

### 6.4 RankFusion-Fix 消融

RankFusion-Fix 结果显示，旧版 current rank_fusion 下 constant reliability 的强结果来自 hidden index bias。改为 `stable_fixed_rank` 之后，constant 方案退回到与 A-best 相近的水平，说明该“强结果”并不具有可解释的语义依据。Final D4 因此明确不使用 bit-index tie-break。

### 6.5 Binarization-Ablation

Binarization-Ablation 显示，在 full matching 条件下，continuous 与 soft-binary 模板优于 hard-binary；但在 protected CTM 条件下，D4 hard-binary CTM 反而是当前最优方案，因此最终仍保留 hard-binary CTM 作为主方案。

## 7. 稳定性与安全性

Final D4 在四个 seed prefix 下的 `large_100` stolen-key EER 分别约为 7.29%、7.31%、7.30% 和 7.30%，其多前缀均值为 7.30%。同时，unknown-key EER 始终保持在接近 0 的水平，revocation 指标也持续高于 guardrail。这说明 Final D4 的改进并非依赖单一 seed 或单一前缀的偶然结果，而是在冻结评估条件下具有较好的重复稳定性。

## 8. 当前局限

当前改进应被界定为稳定的阶段性提升，而非数量级突破。首先，full1024 hard-binary EER 仍保持在 7.82%，说明底层 raw binary 本身尚未改善。其次，Final D4 的 revocation 虽然通过 guardrail，但并不是所有方案中的最高值。再次，soft-binary 与 continuous 在普通识别场景下更强，说明 hard sign 二值化确实存在一定信息损失。最后，当前 frozen 报表已经足以支持写作准备，但并不意味着 protected-template 主问题已经被彻底解决。
补充说明：历史汇总表中随机基线与 PRNG 基线存在轻微来源口径差异，本阶段仅在一致性检查报告中保留 warning，不对旧结果文件做任何回写。


## 9. 下一步工作

后续建议集中在不改变当前 Final D4 结论的前提下，继续优化原始二值模板本身。例如，可以规划 `RawBinary-TailImprove` 与 `SoftBinary-TailImprove` 两条路线，重点分析 genuine bit flip、impostor separation 以及 tail error 分布，并观察更强的 raw binary 表征接入 Final D4 之后，stolen-key EER 是否能够继续下降。

## 10. 总结

当前工作在不改变 backbone、不重新训练模型、不使用 test-global reliability 的前提下，通过 train-only reliability 与 chaotic CTM selected-bit protection，将 frozen Final D4 的 stolen-key EER 稳定降低到 7.29%，同时保持 unknown-key 与 revocation 的安全约束。因此，Final D4 可以作为当前论文与汇报阶段的最终主方案继续推进。
