# Reliability-Validation-Stability

本实验是 `Reliability-Redesign` 之后，对当前主候选 `R7 confidence + genuine stability hybrid` 的稳定性验证。

核心约束：

1. 当前主候选是 `R7_confidence_stability_hybrid_w0p3_0p7_eta0p08`。
2. 本轮固定使用 `stable_fixed_rank`。
3. reliability 必须只从 `train embedding` 统计。
4. `random / shuffled / inverted` 只是 control，不是 deploy 方案。
5. 本轮不训练、不改 raw embedding、不改 raw binary、不做 confidence gate。
6. 目标是判断 `R7` 是否可以升级为正式 deploy 主候选。
7. 最终结论必须区分：
   - performance best
   - deploy allowed
   - stability across seeds / prefixes
   - reliability semantic supported
   - next step: `Deploy-Refine` / `Structural-Prior` / `RawBinary-TailImprove`
