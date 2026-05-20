# Experiment Narrative

## CTM baseline

首先建立 Random / PRNG / Pure Chaos / Confidence / Confidence-Stability 等 protected-template 基线，并确认 Reliability-aware Chaotic CTM 是最平衡的主方法。

## threshold/postprocess failures

随后考察 threshold ranking 与 post-processing 变体。虽然 Low-EER Post-processing Variant 可以把 stolen-key EER 压到更低，但它暴露出 unknown-key 风险与结构漂移问题，因此不能进入最终候选。

## unknown audit

Unknown-Key-Risk-Audit 是整个故事的关键补充。它把 fixed unknown FAR、bootstrap CI 和 risk status 引入主表，从而明确区分了“阈值下没误收”和“unknown-key guardrail 真正通过”这两个不同概念。

## Pareto V1.2

Pareto V1.2 把主方法、反例和 RawBinary 线统一放在同一张多目标图里。结论是：MainCTM 是 deploy-feasible 主方案；PostLow 是 informative but infeasible；RawBinary 线则主要提供安全前沿与 tradeoff 证据。

## RawBinary tail-refine 收口

Tail-v2 通过 FreezeBN/A、Rank+Imp/B、插值点和 ultra-light microtrain 把 RawBinary 线补齐，但没有产出 deploy / near-deploy 新点。因此这条线在 V1.2 后已经可以收口为“RawBinary overlap 改善与 protected CTM discriminability 的 Pareto 权衡”。
