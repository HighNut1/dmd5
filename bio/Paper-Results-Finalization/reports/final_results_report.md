# Final Results Report

## 1. Final Method

最终方法是 Reliability-aware Chaotic CTM。它是当前唯一稳定满足完整 deploy guardrail 的方案，因此继续作为论文主方法。

## 2. Main Results

主方法的 stolen-key EER 为 7.289%，unknown-key EER 为 0.000%，revocation 为 0.409032850862，且 `deploy_feasible=True`。与 Random / PRNG / Pure Chaos / Confidence 系列基线相比，它在保证 unknown-key 安全约束的同时给出了更平衡的 protected-template 认证性能。

## 3. Security Guardrail Results

Low-EER Post-processing Variant 的 fixed unknown FAR 为 0，但 unknown-key EER bootstrap CI 稳定高于 0.001，且结构漂移明显，因此不能作为最终候选。这里必须明确：fixed threshold 下没有观察到误收，并不等价于 unknown-key 风险已经通过。Unknown-key audit 的最终结论仍然是，PostLow 只能作为 Pareto 反例保留。

## 4. Pareto Analysis

Pareto V1.2 进一步说明，单目标低 EER 不足以作为最终标准。Main CTM 是 deploy-feasible solution；PostLow 是 informative but infeasible；FreezeBN/A 与 Rank+Imp/B 则分别代表 RawBinary 线上偏 CTM 和偏 overlap 的两种安全前沿方向。

## 5. RawBinary Tradeoff

FreezeBN/A、Rank+Imp/B、插值点以及 ultra-light microtrain 都没有形成新的 deploy candidate。比如 FreezeBN/A 的 CTM EER 更低，但 overlap 不如 raw baseline；Rank+Imp/B 的 overlap 更好，但 CTM EER 略差；Ultra-light Tail Refinement 进一步改善了一部分 CTM 指标，但没有把 overlap 一起拉回 deploy 区域。因此，RawBinary tail refine 应停止。

## 6. Final Decision

MainCTM is selected as final method.
Tail-v3 is not recommended.
Next step is paper writing or CTM-aware retraining as future work.
