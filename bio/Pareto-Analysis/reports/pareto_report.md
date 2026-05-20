# Pareto Frontier Analysis Report

## 1. 目的

本阶段不是训练模型，也不是改写任何旧实验目录，而是把已有 CTM、可训练保护模板生成、embedding 后处理修正和 RawBinary 微调结果统一整理到一个多目标 Pareto 分析框架中。当前输出强调的是约束下的折中位置，而不是单个最小 EER。附加说明：plots generated，missing source count = 10。

## 2. 指标定义

- `stolen-key EER`：protected template 在 stolen-key 协议下的认证错误率，越低越好。
- `unknown-key EER`：unknown-key 安全风险指标，越低越好，且当前 guardrail 为 `<= 0.001`。
- `revocation`：不同 key 下模板的可撤销/可区分程度，越高越好，且当前 guardrail 为 `>= 0.396`。
- `overlap_proxy`：genuine tail 与 impostor tail 的重叠代理指标，越低越好。
- `bit_flip_vs_R0`：相对 R0 的 bit drift，越低越好。
- `allpairs EER`：full1024 all-pairs 认证误差，越低越好。
- `full1024 gate EER`：full1024 gate 口径误差，越低越好。

## 3. Pareto Dominance 定义

如果 A 在所有参与指标上都不差于 B，并且至少在一个指标上严格更好，那么 A dominates B。反过来，如果 A 的 `stolen-key EER` 更低，但 `unknown-key EER` 更高，那么两者互不支配，因为它们分别在不同目标上占优。

## 4. Authentication vs Unknown-key Security

图：[`auth_vs_unknown.png`](../plots/auth_vs_unknown.png)

后处理低 EER 点把 `stolen-key EER` 压到 `0.069599`，但 `unknown-key EER` 升到 `0.002406`，明显越过 `0.001` 阈值，因此不能被当作最终方案。当前主 CTM 点保持 `unknown-key EER = 0.000000`，仍位于安全区域内。这个图直接说明不能只看单一 EER。

## 5. Authentication vs Revocation

图：[`auth_vs_revocation.png`](../plots/auth_vs_revocation.png)

该图展示认证性能与可撤销性之间的平衡。可训练保护模板生成路线和部分后处理路线可能在 revocation 上不差，但如果 stolen-key 认证性能显著退化，就仍然不适合保留为最终主方案。

## 6. Overlap vs CTM Stolen-key

图：[`overlap_vs_ctm.png`](../plots/overlap_vs_ctm.png)

RawBinary 微调中的 tradeoff 很明显。`freeze BN` 短步数点把 `stolen-key EER` 压到 `0.072663`，但 `overlap_proxy` 升到 `0.057666`；而 `rank+imp` 点把 `overlap_proxy` 压到 `0.055762`，但 `stolen-key EER` 回到 `0.072969`。因此，overlap 改善并不自动等价于 protected CTM 改善。

## 7. Bit Stability Analysis

图：[`bitflip_vs_unknown.png`](../plots/bitflip_vs_unknown.png) 与 [`bitflip_vs_ctm.png`](../plots/bitflip_vs_ctm.png)

bit drift 对 unknown-key 风险和 CTM 稳定性都有影响。Stage2 后处理 unsafe 点的 `bit_flip_vs_R0` 较高，而更保守的 refine 点虽然把 `unknown-key EER` 修回 `0.000094`，却没有保住最强认证收益。这也是后续继续坚持 freeze BN、短步数、低学习率和 selected-bit preservation 的原因。

## 8. Key Findings

1. Protected-template optimization is a constrained multi-objective problem.
2. Lower stolen-key EER can come at the cost of unknown-key security.
3. Raw binary overlap improvement does not always translate to protected CTM improvement.
4. Current reliability-aware chaotic CTM is a balanced safe-region solution.
5. Further RawBinary refinement should be evaluated by Pareto position, not single EER.

## 9. 下一步建议

checkpoint interpolation 可以继续做，但每一个插值点都应追加到 `pareto_master_table` 后再判断。新的点只有在进入 safe-region Pareto frontier，或者显著改善现有安全区域折中时，才值得继续展开。若一轮又一轮调参都无法进入 frontier，就不应继续无限延长试验链条。

## 10. 结论

当前任务应被表述为认证性能、安全性、可撤销性和二值稳定性之间的 Pareto tradeoff，而不是单目标 EER 优化。
