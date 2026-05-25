# RASH-KOST Phase 2 复盘报告：Week10E Feasibility Spec

生成日期：2026-05-24  
阶段目录：`bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1`

## 1. 总结

Week10E 已完成，结论是：

```text
week10e_pass = true
allow_week11a_r0_r1 = true
allow_week11b_r2_r3_r4 = false
teacher_guided_branch_enabled = false
```

这意味着当前可以进入下一阶段的 **Week11A R0/R1-minimal** 计划与执行准备，但不能直接启动完整 RASH-KOST、MTSC-lite、R2/R3/R4、teacher-guided branch 或任何 DB2 gate。

Week10E 的定位被执行为：

```text
规格冻结 + 轻量接口原型 + no-training feasibility audit
```

本阶段没有训练模型，没有写 checkpoint，没有访问 DB2，没有使用 DB1 final 做训练或选择，也没有修改旧实验目录。

## 2. 安全与协议边界

Week10E 保持了当前总计划的核心安全边界：

| 项目 | Week10E 结果 |
|---|---:|
| training_run | false |
| backbone_training | false |
| checkpoint_written | false |
| external_download | false |
| DB2_accessed | false |
| DB1_final_used_for_training | false |
| DB1_final_used_for_selection | false |
| old_directories_modified | false |

主协议被固定为：

```text
primary fold policy = Week9F native 3-fold
candidate selection split = week9f_native_identity_disjoint_cv_holdout
```

补充协议被限制为：

```text
Week9H/Week9I expanded 5-fold diagnostic-only
```

这个选择是正确的。当前主 baseline 仍然是 Week9F，因此 Week11A 的第一轮最小验证应继续在 Week9F native 3-fold 上进行，避免把数据池或 fold 变化误读成模型收益。

## 3. R0 Replay 硬门

Week10E 已确认 R0 replay 可以作为 Week11A 的硬门：

| 指标 | 数值 |
|---|---:|
| baseline GAR | 0.20328776041666666 |
| baseline FAR | 0.022435897435897436 |
| R0 replay GAR | 0.20328776041666666 |
| R0 replay FAR | 0.022435897435897436 |
| wrong-key GAR | 0.0 |
| primary no-key GAR | 0.0 |

R0 replay 的容忍范围注册为：

```text
GAR tolerance = ±0.005
FAR tolerance = ±0.002
wrong-key GAR required = 0
primary no-key GAR required = 0
```

因此，Week11A 必须先跑：

```text
R0_WEEK9F_REPLAY
```

如果 R0 不能复现 Week9F baseline，就不能进入 R1 训练，应先 debug evaluator、pair reconstruction、keyed transform 或 split 对齐。

## 4. No-key 与 Wrong-key 边界

Week10E 已冻结 no-key 规则：

```text
primary no-key = strict missing-key/tag reject
primary no-key GAR = 0 by interface
```

同时保留：

```text
secondary default/zero-key smoke = diagnostic-only
```

关键边界是：

```text
default_zero_key_smoke_affects_R1_A_B_C_gate = false
```

也就是说，default/zero-key smoke 只能用于攻击面诊断，不能影响 R1 的 A/B/C/fail 决策。R1 的硬安全门仍然只看：

```text
wrong-key GAR = 0
primary no-key GAR = 0
```

## 5. A2 Anchor 与资源可用性

Week10E 确认 A2 anchor ready：

```text
a2_anchor_ready = true
```

资源审计确认以下关键依赖可读、存在且只读使用：

| 资源 | 角色 |
|---|---|
| Week9F decision | 主 baseline 与 replay 依据 |
| Week9F native 3-fold manifest | 主 fold policy |
| Week9F fold0/1/2 C0 checkpoints | R0 replay 硬门 |
| Week10A decision | reliability mask 负信号 lineage |
| Week10B decision | calibration 负信号 lineage |
| Week10C decision 与 hard-negative / identity-tail outputs | 条件模块依据 |
| Week10D decision | teacher branch 禁用依据 |
| Week7A A2 embeddings | R1 frozen A2 anchor |
| Week2 DB1 final pair table | diagnostic-only lineage |
| Week9H/Week9I metadata | expanded diagnostic-only lineage |

资源审计没有发现阻塞项：

```text
blocking_issue = false
```

## 6. Pair Sampler 审计

Week10E 确认 pair sampler ready：

```text
pair_sampler_ready = true
deterministic = true
```

各 fold 的 sampler 计数非空：

| fold | same-finger train pairs | impostor train pairs | source-balanced train pairs | cross-source diagnostic pairs | Week10C hard-negative tags | tail identity tags |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3720 | 11136 | 9120 | 4608 | 73 | 23 |
| 1 | 3720 | 11136 | 9120 | 4608 | 106 | 23 |
| 2 | 4848 | 18048 | 9120 | 2304 | 20 | 23 |

同时确认：

```text
holdout_or_selection_set_changed = false
```

这点很重要。R1 可以使用 source-balanced pair-balanced sampler，但它只能作为 data hygiene，不能改变 holdout、selection set 或候选选择协议。

## 7. R0/R1 Registry 冻结

Week10E 已冻结 Week11A 的两个入口：

```text
R0_WEEK9F_REPLAY
R1_MINIMAL_A2_STE_STABLE
```

R0 固定为：

```text
no training
reproduce Week9F C0_SIMHASH_REPLAY + erasure_weighted
```

R1 固定为：

```text
input: frozen A2 1024D prebinary z
head: LayerNorm(1024) -> Linear(1024,1024) -> GELU -> Dropout(0.05) -> Linear(1024,768)
train binary: tanh(alpha * logits)
eval binary: sign(logits)
```

R1 允许的 losses 只有：

```text
L_same
L_imp
L_ent
L_q
L_A2
```

R1 明确禁止：

```text
source_consistency_loss
DANN / domain adversarial loss
teacher loss
ranking auxiliary
local ridge/orientation branch
dynamic stored mask
helper metadata
```

因此，Week11A 的核心问题被压缩为：

```text
只靠 A2-preserve + STE/tanh stable binary head + 基础稳定码损失，
能否在 identity-disjoint holdout 上超过 Week9F replay。
```

这符合当前“先验证模型内最小稳定二值化是否有生命力”的策略。

## 8. Source-balanced Sampler 的边界

Week10E 单独注册了 source-balanced sampler：

```json
{
  "allowed_in_R1": true,
  "role": "data_hygiene_only",
  "not_a_loss": true,
  "must_not_change_holdout_or_selection_set": true
}
```

这个边界需要在 Week11A 继续保持。Week10C 已经发现 source / hard-negative / tail identity 结构，但 R1 不能加入 source consistency loss。R1 可以平衡采样，但不能把 source information 变成优化目标。

换句话说：

```text
R1 可做 source-balanced sampling；
R1 不可做 source adversarial / source consistency / DANN。
```

## 9. Proxy Frontend 可行性

Week10E 确认 proxy frontend ready：

```text
proxy_frontend_ready = true
sample_level_finite_smoke_only = true
```

本阶段只检查：

```text
availability
finite outputs
deterministic mapping
sample-id alignment
```

已明确冻结两个限制：

```text
does_not_claim_proxy_usefulness = true
does_not_allow_R3 = true
```

因此，Week10E 的 proxy frontend 结果只能说明：

```text
后续 R2/R3 若被触发，有可用的 sample-level proxy 接口雏形。
```

它不能说明 quality/orientation/ridge proxy 会提升性能，也不能自动解锁 R3。

## 10. Metric Gate Registry

Week10E 已冻结 R1 的 A/B/C/fail 判断：

### R1 A 级信号

```text
GAR > 0.23 at FAR <= 0.023
wrong-key GAR = 0
primary no-key GAR = 0
action = may_enter_R2
```

### R1 B 级信号

```text
GAR >= 0.21328776041666667
FAR <= 0.022435897435897436
holdout genuine flip reduction >= 10%
wrong-key/no-key not degraded
action = may_cautiously_enter_R2
```

### R1 C 级信号

```text
holdout genuine flip reduction >= 10%
GAR improvement insufficient
action = diagnostic_only_cannot_automatically_enter_R2
```

### R1 fail

```text
GAR_not_improved
flip_not_reduced
FAR_rises
wrong_key_or_primary_no_key_breaks
action = stop_current_RASH_KOST_training_line
```

这个 registry 把 Week11A 的 stop/go 规则固定得比较清楚：R1 不是“只要有一点指标变化就扩模型”，必须至少达到 A/B 级信号才允许进入 R2。

## 11. Conditional Trigger Registry

Week10E 已冻结 R2/R3/R4 的条件触发：

| 后续模块 | 是否 Week10E 直接放行 | 触发条件 |
|---|---:|---|
| R2 quality-gated weighting | 否 | R1 A 或 R1 B |
| R3 ridge/orientation local branch | 否 | R2 positive，或 R1 A 加后续 proxy usefulness evidence |
| R4 ranking/source consistency | 否 | R3 positive |
| teacher-guided branch | 否 | future teacher asset gate passes |

特别关键的是：

```text
source_consistency_loss_must_not_enter_R1 = true
allow_week11b_r2_r3_r4_at_week10e = false
teacher_guided_branch.enabled = false
```

这说明 Week10C 的结构性正信号已经被写入后续路线，但没有被过早塞进 R1。

## 12. 与 Week10B/10C 的关系

Week10E 对上一阶段结论的吸收方式是合理的：

| 上一阶段结果 | Week10E 处理 |
|---|---|
| Week10B calibration 无 main/auxiliary 正信号 | calibration 只保留 analysis-only，不触发 Week11 |
| Week10C domain drift actionable | 记录到 R2/R3/R4 条件模块，不进 R1 loss |
| Week10C hard-negative cluster | 进入 sampler/tag 审计，为后续 hard-negative mining 做准备 |
| Week10C identity-tail cluster | 进入 tail identity tags，为后续 quality/tail audit 做准备 |
| Week10D teacher gate failed | teacher-guided branch disabled |

这让总路线从“直接上完整 MTSC-lite”收紧为：

```text
Week10E spec freeze
  -> Week11A R0/R1-minimal
  -> R1 有 A/B 信号才允许 R2
  -> R2/R3/R4 逐层条件触发
```

## 13. 当前风险与注意事项

### 风险 1：Week9F native 3-fold 仍是小协议

Week11A 继续用它是为了直接对齐 baseline，而不是为了声称更广泛泛化。Week9H/Week9I expanded 5-fold 当前仍只能 diagnostic-only。若后续切换 expanded fold，必须先重跑新的 R0 baseline。

### 风险 2：R1 容量虽小，但仍可能学到 shortcut

R1 使用 frozen A2 与小 head，风险低于 full model，但仍需严格 identity-disjoint holdout、fold variance、wrong-key/no-key 监控。

### 风险 3：source-balanced sampler 容易被误写成 source loss

Week10E 已注册它不是 loss。Week11A 实现时应保持这个边界，不引入 DANN、source consistency 或 source classifier objective。

### 风险 4：proxy frontend 不能被过度解释

当前 proxy 只通过 finite smoke。它不是性能证据，不允许直接启动 R3。

### 风险 5：default/zero-key smoke 不是主 gate

默认/零 key 诊断可用于安全讨论，但不能替代 primary no-key strict reject，也不能影响 R1 A/B/C/fail gate。

## 14. 对下一阶段的建议

现在可以进入下一阶段，但下一阶段应只制定并执行：

```text
Week11A R0/R1 Minimal
```

推荐顺序：

```text
1. Week11A R0 replay hard gate
2. 若 R0 通过，训练 R1_MINIMAL_A2_STE_STABLE
3. 用 Week10E metric gate 判定 R1 A/B/C/fail
4. 只有 R1 A 或 B 才制定 R2 计划
```

下一阶段不应做：

```text
直接启动 R2/R3/R4
直接启动 complete RASH-KOST / MTSC-lite
启用 teacher-guided branch
启用 source consistency loss
存储 dynamic mask / helper metadata
访问 DB2
使用 DB1 final 选择模型或阈值
```

## 15. 结论

Week10E 的结果支持进入 Week11A，但只支持最小验证：

```text
R0_WEEK9F_REPLAY
R1_MINIMAL_A2_STE_STABLE
```

它不支持直接进入完整 RASH-KOST。当前最稳妥的判断是：

```text
Week10E 已完成训练前规格冻结；
R0 replay、A2 anchor、pair sampler、安全 evaluator、proxy smoke 都 ready；
下一步可以制定 Week11A R0/R1-minimal 执行计划；
R2/R3/R4 仍必须等待 R1 A/B 信号或后续条件证据。
```

## 16. 关键文件索引

| 文件 | 用途 |
|---|---|
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/week10e_decision.json` | Week10E 总决策 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/resource_audit.json` | 资源与安全边界审计 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/r0_r1_registry.json` | R0/R1 固定规格 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/loss_registry.json` | R1 loss 与 forbidden 项 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/metric_gate_registry.json` | R1 A/B/C/fail gate |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/conditional_trigger_registry.json` | R2/R3/R4 条件触发 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/security_evaluator_registry.json` | wrong-key/no-key 规则 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/pair_sampler_audit.json` | pair sampler 审计 |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/results/proxy_frontend_feasibility.json` | proxy frontend smoke |
| `bio/newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1/reports/week10e_rashkost_feasibility_spec_report.md` | Week10E 原始阶段报告 |
