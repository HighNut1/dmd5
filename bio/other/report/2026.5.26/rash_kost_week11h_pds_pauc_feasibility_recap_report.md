# RASH-KOST Week11H PDS-pAUC Feasibility Spec 复盘报告

生成日期：2026-05-26  
阶段目录：`bio/newtry/KOST-CTM-Week11H-PDSPaucFeasibilitySpec-v1`

## 1. 阶段定位

Week11H 是 Week11G 失败后的 **no-training feasibility/spec 阶段**，目标不是继续 R1b 头侧修复，而是验证一个新的 decoder-aware repair line 是否具备进入训练前提。

本阶段明确固定：

```text
PDS-pAUC is a new decoder-aware repair line,
not R1b continuation,
not R2/R3/R4.
```

也就是说，Week11H 只回答一个问题：

> 当前 protected-domain soft decoder surrogate 是否足够可信，能不能作为未来 Week11I PDS-A1 minimal training 的训练目标？

它不训练模型、不写 checkpoint、不产生候选模板、不访问 DB2，也不使用 DB1 final 做训练、选择或决策。

## 2. 上一阶段背景

Week11G 的 R1b-B Geometry-Locked Diagnostic Execution 已经说明：几何锁定能缓解一部分问题，但仍无法把 FAR 拉回安全区。

| 阶段 / 方法 | GAR | FAR | 结论 |
|---|---:|---:|---|
| R0 / Week9F baseline | 0.2032877604 | 0.0224358974 | 当前主 baseline |
| R1 minimal | 0.4550781250 | 0.1915064103 | GAR 上升但 FAR 爆炸 |
| R1b-A Impostor-Guarded | 0.4680989583 | 0.2091346154 | hard impostor / entropy 修复失败 |
| R1b-B Geometry-Locked | 0.3549804688 | 0.1427617521 | 几何漂移缓解但仍 fail |

因此，继续在 pre-key/global head-side loss 上打补丁的收益已经很有限。Week11H 的核心转向是：直接让 surrogate 对齐当前 32-bit erasure-weighted protected decoder。

## 3. Week11H 实现内容

新增并执行：

```text
run_week11h_pds_pauc_feasibility_spec.py
src/week11h.py
```

主要产物：

```text
results/resource_audit.json
results/week11g_lineage_summary.json
results/pds_soft_decoder_registry.json
results/pds_temperature_calibration_audit.csv
results/pds_surrogate_calibration_audit.csv
results/pds_surrogate_calibration_summary.json
results/pds_training_candidate_registry.json
results/pds_loss_registry.json
results/pds_metric_gate_registry.json
results/pds_forbidden_scope_registry.json
results/week11h_decision.json
reports/week11h_pds_pauc_feasibility_spec_report.md
```

编译与运行均通过：

```text
python -m py_compile run_week11h_pds_pauc_feasibility_spec.py src/*.py
python run_week11h_pds_pauc_feasibility_spec.py --device auto
```

## 4. Soft Decoder 设计

Week11H 的 soft decoder 显式对齐当前 hard evaluator：

```text
BIT_DIM = 768
SECURITY_BITS = 32
rep_count = 24
decoder = erasure_weighted
erase_q = 0.35
KEY_SEED = 20260524
```

soft path：

```text
b = tanh(alpha * logits), alpha = 3.0
diff = 0.5 * (1 - b_left * b_right)
reshape to [pair, 32, 24]
soft erasure by tau_e
soft weighted majority by tau_p
```

`p_accept` 使用 log-domain 实现：

```text
log_p_accept = sum(log(clamp(p_block, eps, 1.0)))
eps = 1e-6
```

这避免了 32 个 logical blocks 相乘造成的数值下溢，也让未来 PDS-pAUC loss 可以基于稳定的 `log_p_accept` / stable BCE 实现。

## 5. 温度校准结果

温度选择只使用 train-fold calibration，不使用 holdout 选参，也不使用 DB1 final 决策。

搜索空间：

```text
tau_e in {0.03, 0.05, 0.08}
tau_p in {0.05, 0.08, 0.12}
```

最终选择：

```text
tau_e = 0.03
tau_p = 0.05
```

校准结果：

| split | ECE | Brier | Spearman | top-1% impostor precision | top-5% impostor precision |
|---|---:|---:|---:|---:|---:|
| train / ALL | 0.019359 | 0.020189 | 0.974862 | 1.000000 | 0.696305 |
| holdout / ALL | 0.047713 | 0.046207 | 0.972299 | 1.000000 | 0.997997 |
| DB1 final diagnostic / ALL | 0.042857 | 0.039916 | 0.976501 | 1.000000 | 0.994658 |

Week11H hard pass 条件为：

```text
ECE <= 0.05
Brier <= 0.10
Spearman >= 0.60
top_1pct_impostor_overlap_with_true_accept >= 0.30
```

实际 holdout 全部满足，因此：

```text
surrogate_calibration_grade = hard_pass
surrogate_calibration_pass = true
```

## 6. 决策结果

`week11h_decision.json` 的核心结论：

```json
{
  "week11h_pass": true,
  "training_run": false,
  "pds_pauc_decoder_aware_repair_line": true,
  "not_r1b_continuation": true,
  "not_r2_r3_r4": true,
  "surrogate_calibration_grade": "hard_pass",
  "surrogate_calibration_pass": true,
  "allow_week11i_pds_a1_training": true,
  "allow_week11i_pds_a2_auxiliary": false,
  "recommended_next_action": "Week11I_PDS_A1_minimal_training"
}
```

这说明 Week11H 成功通过训练前 soft decoder 闸门。下一步允许制定并执行 **Week11I PDS-A1 minimal training**，但只允许 A1 minimal，不允许直接启用 PDS-A2 auxiliary、R2/R3/R4 或 full RASH-KOST。

## 7. 安全与协议边界

资源审计确认：

```text
training_run = false
DB2_accessed = false
DB1_final_used_for_training = false
DB1_final_used_for_selection = false
diagnostic_db1_final_used_for_decision = false
candidate_selection_uses_dev_only = true
old_directories_modified = false
checkpoint_written = false
raw_biometric_bits_written = false
protected_templates_written = false
helper_metadata_written = false
```

DB1 final 只出现在 diagnostic 行中，不参与 tau 选择、surrogate pass/fail 或 Week11I 许可决策。

## 8. 关键发现

第一，当前 soft decoder surrogate 与 hard decoder 的排序关系非常强。Holdout Spearman 达到 `0.972299`，说明 `p_accept` 能很好追踪 hard decoder score 的风险排序。

第二，top-risk overlap 非常高。Holdout top-1% impostor precision 为 `1.0`，top-5% 为 `0.997997`，说明 surrogate 能准确捕获当前 false accept 高风险区。这对未来 pAUC / masked XBM 训练非常关键。

第三，PDS-pAUC 的训练前提成立。与 R1b-A/B 不同，PDS 不再只依赖 global pre-key bit distance，而是直接围绕 protected-domain decoder 的 soft all-block-pass 风险建模。

第四，本阶段只证明 surrogate 可信，不证明 PDS-A1 训练一定成功。Week11I 仍必须严格受限，且需要用 GAR/FAR、block accept delta、chunk collapse、impostor flip、wrong-key/no-key 等指标重新判定。

## 9. 下一阶段建议

建议下一阶段进入：

```text
Week11I PDS-A1 Minimal Training
```

初始训练只允许：

```text
1.00 * L_pd_bce
+ 0.40 * L_pAUC
+ 0.30 * L_masked_circle_xbm
+ lambda_same(t) * L_same
+ 0.03 * L_q
+ 0.05 * L_bal
```

其中 PDS-A2 auxiliary 仍保持关闭：

```text
L_RKD_imp = disabled
L_chunk_CVaR = disabled
```

只有 PDS-A1 出现 mechanism-positive signal 后，才允许讨论 PDS-A2。

Week11I 仍应禁止：

```text
DB2
DB1 final training/selection/decision
joint decoder design
new ECC
teacher branch
source consistency / DANN
local ridge/orientation branch
ranking auxiliary
dynamic stored mask
helper metadata
raw biometric bits output
protected template output
best-by-holdout checkpoint selection
R2/R3/R4
```

## 10. 最终结论

Week11H 是当前阶段少见的正信号：它没有产生新模型候选，但成功证明 **protected-domain soft decoder surrogate 是可信的训练目标**。

因此，总结为：

```text
Week11H pass；
PDS-pAUC surrogate hard_pass；
允许进入 Week11I PDS-A1 minimal training；
不允许 PDS-A2、R2/R3/R4、DB2 或 full RASH-KOST；
下一阶段目标是验证 decoder-aware loss 是否能在控制 FAR 的同时保留 GAR。
```

这条线比继续修补 R1b-A/B 更有希望，因为它终于把训练目标和最终 secure-template evaluator 对齐了。
