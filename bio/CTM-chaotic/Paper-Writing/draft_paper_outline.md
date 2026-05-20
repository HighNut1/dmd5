# Draft Paper Outline

Title: Reliability-aware Chaotic Cancelable Binary Template Protection for Fingerprint Authentication

中文标题：面向指纹认证的可靠性感知混沌可取消二值模板保护方法

## 1. Introduction

- 说明模板保护在指纹认证中的必要性，以及 stolen-key / unknown-key / revocation 三类指标同时约束下的问题复杂性。
- 引出 hard-binary 表示的部署价值与信息损失之间的矛盾。
- 概述本文目标：在不依赖重训练的条件下，通过 train-only reliability 与 chaos-based CTM 降低 protected-template 场景的 stolen-key EER。

## 2. Related Work

### 2.1 Biometric Template Protection

- 回顾生物模板保护的基本目标，包括可撤销性、不可逆性与认证准确率之间的平衡。
- 说明现有方法常在安全指标与识别性能之间存在折衷。

### 2.2 Cancelable Templates

- 介绍 cancelable biometrics 的 key-dependent transformation 思路。
- 讨论 key 泄露假设下 stolen-key 场景对模板保护方法提出的更高要求。

### 2.3 Deep Hashing and Binary Biometric Representation

- 总结深度二值化表征在生物识别中的应用。
- 说明 hard binary、soft binary 与 continuous representation 在匹配性能和可部署性上的差异。

### 2.4 Chaos-based Security Mechanisms

- 回顾基于 chaos 的随机化、映射与 key-dependent protection 机制。
- 指出纯 chaos 机制的收益通常有限，需要与可解释的 reliability prior 结合。

## 3. Baseline and Problem Formulation

- 定义 full1024 hard-binary baseline 与 protected CTM baseline。
- 给出 stolen-key、unknown-key 与 revocation 指标的任务设定。
- 指出早期随机 / PRNG / pure chaos 方案在 7.9% 左右徘徊的问题。

## 4. Proposed Method

### 4.1 Hard-binary Fingerprint Template

- 说明 raw embedding 经 `hard_sign` 得到长度为 1024 的二值模板。
- 解释为何最终方案仍保留 hard-binary 作为 protected-template 主模板。

### 4.2 Train-only Bit Reliability

- 定义 `confidence_mean` 与 `genuine_stability` 的训练集估计方式。
- 强调 reliability 仅来自训练集，不使用 test-global 信息。

### 4.3 Stable Rank Fusion

- 给出 `0.3 * rank(confidence) + 0.7 * rank(stability)` 的融合规则。
- 说明 `stable_fixed_rank` 如何避免 hidden index bias。

### 4.4 Chebyshev Chaotic CTM Selection

- 描述 Chebyshev chaos 如何生成 key-dependent selected-bit pattern。
- 说明 `order=6`、`burn_in=100`、`G=768` 与 `eta=0.04` 对当前最终方案的固定角色。

### 4.5 Confidence-weighted Hamming Matching

- 解释如何在 selected bits 上执行 confidence-weighted Hamming。
- 说明权重设计与 deployability 之间的关系。

## 5. Experiments

### 5.1 Dataset and Protocol

- 说明当前实验建立在既有冻结 embedding 与 frozen Paper-Results 基础上。
- 强调本写作准备阶段不重跑实验、不重算 EER。

### 5.2 Evaluation Metrics

- 定义 stolen-key EER、unknown-key EER、revocation unlinkability 与 prefix stability。
- 说明 large_30 / large_50 / large_100 的不同窗口含义，避免口径混用。

### 5.3 Main Results

- 展示 Final D4 与随机、PRNG、A-best、Train confidence_mean、R7 的主结果比较。
- 突出 Final D4 在保持 guardrail 的同时取得最低 stolen-key EER。

### 5.4 Ablation Studies

- 分析 KC-NCT、chaos selector、reliability、RankFusion-Fix 等消融。
- 说明为什么最终不保留 KC-NCT、test-global reliability 与 bit-index tie-break。

### 5.5 Binarization Analysis

- 比较 full matching 与 protected CTM 两种场景下的 continuous / soft / hard binary 表现。
- 解释为何 hard-binary CTM 在当前 protected-template 目标下仍是最佳主方案。

## 6. Discussion

- 讨论当前提升的性质是稳定阶段性改进，而非底层表示的根本跃迁。
- 解释 revocation、deployability 与 raw binary information loss 之间的剩余矛盾。
- 总结为什么下一步应优先优化 raw binary tail behavior。

## 7. Conclusion

- 总结本文提出的 train-only reliability-aware chaotic CTM 方案。
- 重申 Final D4 作为当前 frozen final candidate 的结论，以及对后续 RawBinary / SoftBinary TailImprove 的衔接价值。
