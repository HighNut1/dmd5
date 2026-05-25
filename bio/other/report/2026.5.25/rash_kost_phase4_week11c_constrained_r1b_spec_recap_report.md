# RASH-KOST Phase 4 / Week11C Constrained R1b Spec 复盘报告

生成日期：2026-05-25  
阶段目录：`bio/newtry/KOST-CTM-Week11C-ConstrainedR1bSpec-v1/`

## Executive Summary

Week11C 已完成，结论是：**规格冻结通过，但没有训练、没有候选模型通过、没有解锁 R2/R3/R4**。

本阶段把 Week11B 的失败归因正式收束为两个受限 R1b 候选：

```text
R1b-A Impostor-Guarded
R1b-B Geometry-Preserved
```

执行优先级已冻结为：

```text
Week11D-0: R1 replay hard gate
Week11D-A: R1b-A first-line repair
Week11D-B: R1b-B conditional second-line / mechanism diagnostic only
```

最重要的执行边界是：

```text
R1b-A 允许 first pass；
R1b-B 只有条件触发；
A+B 禁用 first pass；
block-level surrogate 禁用 first pass；
R2/R3/R4 仍然 locked；
DB2 sealed；
DB1 final diagnostic-only；
candidate selection uses dev only。
```

因此，下一步合理进入 **Week11D R1 replay + R1b-A first-line execution planning**，而不是进入完整 RASH-KOST、R2/R3/R4、A+B 或 block-level surrogate。

## Inputs And Lineage

Week11C 的直接输入来自 Week11A/Week11B：

| 项目 | 数值 / 状态 |
|---|---:|
| R0 baseline GAR | `0.20328776041666666` |
| R0 baseline FAR | `0.022435897435897436` |
| Week11A R1 GAR | `0.455078125` |
| Week11A R1 FAR | `0.19150641025641027` |
| Week11A R1 genuine flip reduction | `0.18273388386796152` |
| Week11A R1 impostor flip | `0.411964351295406` |
| Week11B dominant failure mode | `mixed` |
| Week11B R1 signal grade | `fail` |
| Week11B allow_r1b_design | `true` |
| Week11B allow_week11b_r2 | `false` |
| Week11B allow_week11b_r3_r4 | `false` |

Week11B 的 active failure modes 已被 Week11C 作为 R1b 设计依据：

```text
bit_collapse
hard_negative_concentration
a2_geometry_drift
block_level_mismatch
training_eval_objective_mismatch
```

这意味着 Week11C 的定位不是“继续扩大模型”，而是把允许空间压缩为：

```text
更强 L_imp / safer impostor sampling；
pairwise A2/R0 geometry preserve；
bit entropy / effective-rank regularization；
block-level FAR-aware surrogate 仅作为 future conditional。
```

## Week11C Outputs

本阶段生成了以下主要文件：

```text
results/resource_audit.json
results/week11b_lineage_summary.json
results/r1b_candidate_registry.json
results/r1b_a_loss_sampler_registry.json
results/r1b_b_loss_sampler_registry.json
results/r1b_metric_gate_registry.json
results/r1b_execution_order_registry.json
results/r1b_forbidden_scope_registry.json
results/week11c_decision.json
reports/week11c_constrained_r1b_spec_report.md
```

`week11c_decision.json` 核心结果：

```json
{
  "week11c_pass": true,
  "training_run": false,
  "allow_week11d_r1_replay": true,
  "allow_week11d_r1b_a": true,
  "allow_week11d_r1b_b": "conditional_after_R1b_A",
  "allow_week11d_a_plus_b": false,
  "allow_block_level_surrogate": false,
  "allow_r2_r3_r4": false,
  "candidate_selection_uses_dev_only": true,
  "DB2_accessed": false,
  "DB1_final_used_for_training": false,
  "DB1_final_used_for_selection": false,
  "diagnostic_db1_final_used_for_decision": false
}
```

## Frozen Candidate A: R1b-A Impostor-Guarded

R1b-A 是 first-line repair，直接针对：

```text
same_loss_overdominance
hard_negative_concentration
bit_collapse_or_high_correlation
```

固定模型与训练默认：

```text
input: frozen A2 1024D
head: same as Week11A StableHead
train binary: tanh(beta * logits), beta = 3.0
eval binary: sign(logits)
init: from scratch
warm-start from failed R1: false
steps_per_fold: 800
primary_seed_rule: 20260524 + fold
confirmatory_seed_rule: 20260525 + fold, only if provisional signal passes
optimizer: AdamW
lr: 3e-4
weight_decay: 0.01
grad_clip: 1.0
warmup_steps: 50
schedule: cosine_decay_to_3e-5
```

固定 loss：

```text
L_A =
0.60 * L_same
+ 1.00 * L_imp_rand
+ 1.50 * L_imp_hard
+ 0.05 * L_bal
+ 0.20 * L_var
+ 0.10 * L_cov
+ 0.03 * L_q
+ 0.10 * L_A2_sample
```

固定 sampler 规则：

```text
hard impostor pool = train-fold only frozen R0 pre-key similarity
hard pool per anchor = top min(20, max(1, ceil(10% available impostor partners)))
if fewer than 3 impostor partners exist:
  mark hard_pool_limited
  sample random impostor instead
source-balanced quota = same-source / cross-source balanced when available
endpoint identity hard-impostor share <= 15% per epoch
endpoint quota is hard rule
```

R1b-A 禁止使用：

```text
holdout
DB1 final
DB2
Week11B false-accept pairs as training samples
```

## Frozen Candidate B: R1b-B Geometry-Preserved

R1b-B 是 conditional second-line / mechanism diagnostic，不是默认必跑候选。

它只允许在以下条件之一成立时执行：

```text
1. A reaches provisional signal but fails full gate; OR
2. A reduces FAR by >=50% vs R1 but A2 geometry drift or block mismatch remains active; OR
3. A has no signal but B is explicitly labeled mechanism diagnostic, not go/no-go candidate.
```

固定模型与训练默认：

```text
input/head/evaluator: same as R1b-A
init: from scratch
steps_per_fold: 800
primary_seed_rule: 20260524 + fold
confirmatory_seed_rule: 20260525 + fold, only if provisional signal passes
lr: 2e-4
teacher relation cache: train-fold only frozen R0 logits
fallback teacher: frozen A2 embeddings
trainable teacher branch: false
```

固定 loss：

```text
L_B =
0.70 * L_same
+ 0.80 * L_imp_rand
+ 0.50 * L_RKD_distance
+ 0.20 * L_RKD_angle
+ 0.80 * L_geom_imp_asymmetric
+ 0.03 * L_q
+ 0.05 * L_bal
```

固定安全边界：

```text
teacher target must be pre-key internal relations only
keyed/protected block ratio as teacher target = false
source loss = false
source-balanced quota is data hygiene only
```

## Gates Frozen For Week11D

Full gate：任一单独候选必须全部满足，才允许讨论 R2 预注册。

| Metric | Gate |
|---|---:|
| GAR | `>= 0.23` |
| FAR | `<= 0.023` |
| wrong-key GAR | `0` |
| primary no-key GAR | `0` |
| genuine flip reduction vs R0 | `>= 0.10` |
| impostor flip | `>= 0.45` |
| effective rank proxy | `>= 24` |
| mean abs offdiag bit corr | `<= 0.22` |
| impostor block accept-rate delta vs R0 | `<= +0.02` |
| worst-fold FAR | `<= 0.05` |
| candidate selection | `dev only` |

Provisional signal gate：用于决定是否追加 confirmatory seed 或条件执行 B。

| Metric | Gate |
|---|---:|
| FAR relative reduction vs R1 | `>= 0.50` |
| GAR | `>= R0 GAR = 0.20328776041666666` |
| impostor flip | `>= 0.44` |
| effective rank proxy | `>= 22` |
| wrong-key / no-key | not degraded |
| candidate selection | dev only |

## Execution Policy Frozen

Week11D 执行顺序已冻结为：

```text
1. R1 replay hard gate
2. R1b-A Impostor-Guarded
3. R1b-B only if conditional trigger passes
```

具体决策规则：

| R1b-A 结果 | 后续 |
|---|---|
| A full gate passed | 可规划 R2 pre-registration；B 仅作为机制对照 |
| A provisional only | 允许运行 B |
| A FAR drops >=50% but geometry/block residual remains | 允许运行 B |
| A no signal | 不运行 B，除非显式标为 mechanism diagnostic |
| A/B both fail | 停止当前 R1b training line 或转 paper pack |
| block-level surrogate | 只作为 future spec，不进入 first pass |
| A+B | 只作为 future spec，不进入 first pass |

## Forbidden Scope

Week11C 与后续 Week11D R1b 必须继续禁止：

```text
R2/R3/R4
full RASH-KOST / MTSC-lite
teacher branch
external teacher asset
DB2
DB1 final training/selection/decision
source consistency loss / DANN
local ridge/orientation branch
ranking auxiliary
dynamic stored mask
helper metadata
calibration module
best-by-holdout checkpoint selection
raw biometric bits / protected templates output
```

DB1 final 只允许作为后续执行报告中的 diagnostic-only replay，不得影响任何 gate。

Week11B false-accept pairs 只允许作为 diagnostic-only evidence，不得反哺训练。

## Interpretation

Week11C 的意义是把“R1 失败后仍可修复”的空间正式压缩到一个可执行、可审计、可停止的 R1b 规格中。

它没有声称 R1b 会成功，也没有改变 Week11A/Week11B 对 R1 的失败判断：

```text
Week11A R1 remains fail.
Week11B candidate_pass remains false.
Week11C is spec pass, not model pass.
```

最关键的设计判断是：

```text
先修 impostor separation + bit diversity；
再视 A 的结果决定是否修 pairwise geometry；
暂不触碰 block-level surrogate；
不把 A+B 包装成 first-pass 方法；
不绕过预注册纪律进入 R2/R3/R4。
```

## Next Step

下一阶段建议制定：

```text
Week11D R1 Replay + R1b-A First-Line Execution Plan
```

Week11D 的第一轮应该只包含：

```text
R1 replay hard gate
R1b-A Impostor-Guarded training/evaluation
R1b-A full/provisional/fail decision
```

R1b-B 只能在 A 的结果满足 Week11C 触发条件后执行。A+B、block-level surrogate、R2/R3/R4 均不应进入 Week11D first pass。

