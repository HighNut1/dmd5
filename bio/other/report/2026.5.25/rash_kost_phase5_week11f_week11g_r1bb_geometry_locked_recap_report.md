# RASH-KOST Phase 5 复盘报告：Week11F / Week11G R1b-B Geometry-Locked Diagnostic

生成日期：2026-05-25  
规格阶段目录：`bio/newtry/KOST-CTM-Week11F-R1bBGeometryLockedDiagnosticSpec-v1/`  
执行阶段目录：`bio/newtry/KOST-CTM-Week11G-R1bBGeometryLockedExecution-v1/`

## Executive Summary

Week11F / Week11G 已完成，结论是：**R1b-B Geometry-Locked 机制诊断执行成功，但候选失败，没有达到 mechanism-positive，更没有达到 full gate；当前 head-side 训练线不应自动继续扩展。**

R1b-B 的核心目标是验证：

```text
如果用 R0/C0 pairwise geometry 锁住 impostor topology，
是否能在保留 same-finger stability 的同时降低 R1/R1b-A 的 FAR 爆炸？
```

结果显示，几何锁定确实带来局部改善：

```text
R1b-A FAR: 0.2091346154
R1b-B FAR: 0.1427617521
FAR 相对 R1b-A 下降约 31.74%
block accept delta vs R1b-A: -0.06637
pairwise geometry drift reduced vs R1b-A: true
```

但改善幅度不够，主要失败点仍然非常明确：

```text
FAR 仍远高于 0.023；
FAR 相对 R1b-A 降幅未达到 50%；
impostor flip 仍只有 0.411895，低于 0.44 / 0.45 门槛；
worst-fold FAR 仍为 0.149203；
block accept delta vs R0 仍为 +0.120326。
```

因此 Week11G decision 为：

```text
r1bb_signal_grade = fail
mechanism_signal_strength = none
allow_r2_pre_registration = false
allow_confirmatory_seed = false
recommend_r1bc_block_chunk_spec = false
recommend_stop_head_side_line = true
```

一句话总结：

> **Geometry locking 能缓解 R1b-A 的一部分 FAR 爆炸，但不能把二值码带回安全区；当前证据已经不支持继续用 head-side loss/sampler 小修小补来推进候选。**

## Protocol And Safety

本轮严格遵守 Week11F 预注册边界。

| 项目 | Week11F | Week11G |
|---|---:|---:|
| training_run | false | true |
| training_scope | spec only | R1b-B Geometry-Locked head only |
| backbone_training | false | false |
| candidate_selection_uses_dev_only | true | true |
| DB2_accessed | false | false |
| DB1_final_used_for_training | false | false |
| DB1_final_used_for_selection | false | false |
| diagnostic_db1_final_used_for_decision | false | false |
| allow_r2_r3_r4 | false | false |
| allow_block_level_surrogate | false | false |
| allow_chunk_loss | false | false |
| allow_protected_domain_hard_sampler | false | false |

Week11G 明确没有运行：

```text
A+B
confirmatory seed
block-level surrogate
chunk loss
protected-domain hard sampler
R2/R3/R4
teacher branch
DB2
DB1-final selection
```

checkpoint 策略符合计划：只保存 3 个 final minimal R1b-B head checkpoint，不保存 raw biometric bits、protected templates、helper metadata 或 DB1-final-derived state。

## Week11F Spec Freeze

Week11F 将 R1b-B 固定为 narrow mechanism diagnostic，而不是 full RASH-KOST 或新主线。

固定模型：

```text
input: frozen A2 1024D
head: same Week11A StableHead
init: from scratch
warm-start from failed R1/R1b-A: false
train binary: tanh(3.0 * logits)
eval binary: sign(logits)
steps: 800 / fold
seed: 20260524 + fold
optimizer: AdamW
lr: 2e-4
weight_decay: 0.01
grad_clip: 1.0
```

固定 loss：

```text
L_B =
lambda_same(t) * L_same
+ 0.80 * L_imp_rand
+ 0.50 * L_RKD_distance
+ 0.20 * L_RKD_angle
+ 0.80 * L_geom_imp_asymmetric
+ 0.03 * L_q
+ 0.05 * L_bal
```

同类稳定性采用延迟 schedule：

```text
steps 0-200:   lambda_same(t) = 0.05
steps 200-500: lambda_same(t) ramps 0.05 -> 0.35
steps 500-800: lambda_same(t) ramps 0.35 -> 0.70
```

几何锁定项固定为：

```text
distance = normalized soft-Hamming distance
larger distance = less similar
delta = 0.02
L_geom_imp = mean_imp max(0, d_R0(i,j) - d_R1b(i,j) - delta)^2
```

其含义是：**只惩罚 R1b-B 把 impostor pair 拉得比 R0 更近太多的情况**，不强制所有 impostor 越远越好。

## Week11G Execution

Week11G 先通过 R1 replay hard gate，然后训练 R1b-B。

R1 replay gate：

```text
r1_replay_pass = true
R0 replay GAR/FAR = 0.2032877604 / 0.0224358974
R1 replay GAR/FAR = 0.4550781250 / 0.1915064103
wrong-key GAR = 0
primary no-key GAR = 0
```

Relation cache 审计显示，三折均使用预期的 R0/C0 logits：

| fold | relation_cache_source | fallback_used | impostor_margin |
|---:|---|---:|---:|
| 0 | R0_C0_logits | false | 0.42 |
| 1 | R0_C0_logits | false | 0.42 |
| 2 | R0_C0_logits | false | 0.42 |

这说明本轮确实是在检验 **R0/C0 geometry lock**，不是 fallback 到 A2 geometry 的替代实验。

训练日志也符合 Week11F schedule：

| fold | step | lambda_same(t) | 备注 |
|---:|---:|---:|---|
| 0 | 1 / 200 / 400 / 800 | 0.05 / 0.05 / 0.25 / 0.70 | schedule 正常 |
| 1 | 1 / 200 / 400 / 800 | 0.05 / 0.05 / 0.25 / 0.70 | schedule 正常 |
| 2 | 1 / 200 / 400 / 800 | 0.05 / 0.05 / 0.25 / 0.70 | schedule 正常 |

没有额外外层 same-loss multiplier。

## Main Results

核心结果对比如下：

| 指标 | R0 | R1 | R1b-A | R1b-B |
|---|---:|---:|---:|---:|
| holdout GAR | 0.2032877604 | 0.4550781250 | 0.4680989583 | 0.3549804688 |
| holdout FAR | 0.0224358974 | 0.1915064103 | 0.2091346154 | 0.1427617521 |
| wrong-key GAR | 0.0 | 0.0 | 0.0 | 0.0 |
| primary no-key GAR | 0.0 | 0.0 | 0.0 | 0.0 |
| genuine flip reduction vs R0 | 0.0 | 0.1827338839 | 0.2435286790 | 0.1653099334 |
| impostor flip | 0.4682686743 | 0.4119643513 | 0.3852177373 | 0.4118954911 |
| effective rank proxy | 未列 | 47.522720 | 47.337742 | 55.807899 |
| mean abs offdiag bit corr | 未列 | 未列 | 0.200228 | 0.163226 |
| worst-fold FAR | 约 0.0224 量级 | 0.261029 | 0.265931 | 0.149203 |

R1b-B 相对 R1b-A 的改善：

| 指标 | 变化 |
|---|---:|
| FAR relative reduction vs R1b-A | 0.317369 |
| block accept delta vs R1b-A | -0.066373 |
| effective rank | 47.337742 -> 55.807899 |
| mean abs offdiag bit corr | 0.200228 -> 0.163226 |
| pairwise geometry drift reduced | true |

但是 R1b-B 仍显著失败：

| Gate 项 | 要求 | R1b-B | 结果 |
|---|---:|---:|---|
| FAR | <= 0.023 | 0.142762 | fail |
| FAR reduction vs R1b-A | >= 50% | 31.74% | fail |
| impostor flip | >= 0.44 / 0.45 | 0.411895 | fail |
| worst-fold FAR | <= 0.05 | 0.149203 | fail |
| block accept delta vs R0 | <= +0.02 | +0.120326 | fail |

DB1 final diagnostic-only 结果：

```text
GAR/FAR = 0.5232142857 / 0.1615584936
```

该结果只作诊断，不参与 selection、gate 或下一阶段授权。

## Gate Decision

Week11G 的 decision：

```json
{
  "week11g_execution_pass": true,
  "r1_replay_pass": true,
  "r1bb_training_started": true,
  "r1bb_signal_grade": "fail",
  "mechanism_signal_strength": "none",
  "allow_r2_pre_registration": false,
  "allow_confirmatory_seed": false,
  "recommend_r1bc_block_chunk_spec": false,
  "block_chunk_spec_requires_new_review": true,
  "recommend_stop_head_side_line": true
}
```

Full gate fail reasons：

```text
FAR_above_required
impostor_flip_below_required
worst_fold_FAR_above_required
block_accept_delta_above_full_gate
```

Mechanism gate fail reasons：

```text
FAR_reduction_vs_R1bA_below_required
impostor_flip_below_required
```

因此不能进入：

```text
R2 pre-registration
confirmatory seed
R1b-C block/chunk spec
A+B
block-level surrogate
chunk loss
protected-domain hard sampler
```

## Findings

### 1. Geometry lock 有效，但效力不足

R1b-B 相对 R1b-A 降低了 FAR：

```text
0.2091346154 -> 0.1427617521
```

同时 block accept delta vs R1b-A 下降：

```text
-0.0663728565
```

并且 pairwise geometry drift reduced vs R1b-A 为 true。

这说明 Week11E 的 `pairwise_geometry_drift_active=true` 不是噪声；约束几何确实会改善一部分 false accept 机制。

### 2. 但 head-side geometry preserve 无法恢复 secure-template 安全区

R1b-B 的 FAR 仍是 R0 的约 6.36 倍：

```text
0.1427617521 / 0.0224358974 ≈ 6.36
```

block accept delta vs R0 仍高达：

```text
+0.1203258540
```

这说明问题不只是 pairwise geometry 被破坏，而是 learned binary head 在 protected-domain block decoder 下仍产生大量 impostor pass-like structures。

### 3. Impostor flip 没有恢复

R1b-B 的 impostor flip：

```text
0.4118954911
```

几乎和 R1 的：

```text
0.4119643513
```

一致，虽然比 R1b-A 的 `0.3852177373` 好很多，但仍明显低于 R0 的 `0.4682686743`。

这意味着 R1b-B 修复了部分几何漂移，但没有恢复不同手指二值码应有的近随机分离。

### 4. Bit diversity 指标改善，但不是决定性瓶颈

R1b-B 的 effective rank 和 bit corr 都较好：

```text
effective_rank_proxy = 55.807899
mean_abs_offdiag_bit_corr = 0.163226
near_constant_bit_count = 0
```

这些指标通过了 full/mechanism gate 的 rank/corr 部分，但 FAR 仍然严重超标。这说明当前主要问题不是全局 bit collapse，而是：

```text
impostor pair 在 decoder-aligned protected block/chunk 层面仍过度接近；
全局二值熵足够，并不代表 secure-template FAR 可控。
```

### 5. Worst-fold 仍然高，fold/tail 风险未消失

R1b-B worst-fold FAR：

```text
0.1492034314
```

虽然比 R1 / R1b-A 的 worst-fold 低，但仍远高于 `0.05` 上限。这说明 tail identity / fold instability 仍在，只是被几何锁定部分缓解。

## Interpretation

Week11G 给出的最重要信息不是“R1b-B 失败”，而是更精确地定位了当前技术线的边界：

```text
1. 从 R1/R1b-A/R1b-B 连续结果看，模型内二值头确实能降低 genuine flip；
2. 但只要 same-finger stability 被学习出来，impostor flip 就持续跌到约 0.41；
3. geometry lock 可以把 FAR 从 0.209 拉到 0.143；
4. 但它不能把 FAR 拉回 0.023 安全区；
5. 全局 bit entropy/rank/corr 不是唯一瓶颈；
6. secure-template decoder-aligned block/chunk 风险仍然主导 FAR。
```

这意味着当前的 head-side constrained repair 已经接近尽头。继续调 R1b-A 或 R1b-B 的 loss 权重，很可能只是在 GAR、same flip、FAR 之间挤压同一个 trade-off，而不是打开新机制。

## Recommendation

基于预注册 gate，当前推荐是：

```text
recommend_stop_head_side_line = true
```

更具体地说：

```text
不应自动进入 R2；
不应自动跑 confirmatory seed；
不应自动进入 R1b-C block/chunk spec；
不应自动加入 block-level surrogate；
不应自动把 protected-domain hard sampler 塞进训练；
不应把 R1b-A+B 合并成新候选。
```

如果后续仍要推进，必须先另开 review，而不是继续训练：

```text
Option A: 停止当前 head-side 训练线，转 failure-aware paper pack；
Option B: 单独制定 block/chunk-level surrogate 风险审查 spec；
Option C: 回到 fingerprint-native representation / local-ridge branch 的更大结构问题，但这已超出 R1b 范围。
```

其中最符合当前纪律的是：

```text
先做阶段复盘和论文包整理；
只有在明确接受 block/chunk surrogate 的 overfit 和 leakage 风险后，
才另开 R1b-C / Week11H review spec。
```

## Final Judgment

Week11G 的最终判断：

```text
execution_pass = true
candidate_pass = false
r1bb_signal_grade = fail
mechanism_signal_strength = none
allow_r2_pre_registration = false
recommend_stop_head_side_line = true
```

一句话结论：

> **R1b-B 证明“几何锁定”是有用的诊断机制，但不是足够的修复机制；当前 R1/R1b head-side 路线已经无法在不引入更高风险模块的情况下，把 FAR 拉回 Week9F 安全区。**

