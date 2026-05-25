# RASH-KOST Phase 1 复盘报告：Week10B / Week10C Audits

生成日期：2026-05-24  
阶段目录：

- `bio/newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1`
- `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1`

## 1. 总结

Phase 1 已完成两个低成本、无训练审计：

1. `Week10B Protected Calibration Scan`
2. `Week10C Hard-Negative / Domain Drift Audit`

这一阶段没有训练模型，没有访问 DB2，没有修改旧阶段结果，也没有使用 DB1 final 做候选选择。主协议继续固定为 **Week9F native 3-fold**，因此可以直接对齐当前主 baseline：

```text
Week9F C0_SIMHASH_REPLAY + erasure_weighted
GAR = 0.20328776041666666
FAR = 0.022435897435897436
```

最终结论很清楚：

```text
Week10B：calibration/threshold 不是当前主杠杆。
Week10C：错误具有结构性，尤其是 binary source shortcut、hard-negative endpoint 聚集、identity-tail 聚集和 fold variance。
```

因此，Phase 1 支持进入 `Week10E RASH-KOST Feasibility Spec`，但不支持直接跳到完整 RASH-KOST 训练。下一步仍应先做 Week10E 硬门：replay、A2 anchor、safe fold、pair sampler、wrong-key/no-key evaluator、DB1/DB2 边界。

## 2. 协议与安全边界

两阶段 resource audit 均通过：

| 项目 | Week10B | Week10C |
|---|---:|---:|
| training_run | false | false |
| backbone_training | false | false |
| DB2_accessed | false | false |
| DB1_final_used_for_training | false | false |
| DB1_final_used_for_selection | false | false |
| old_directories_modified | false | false |
| external_download | false | false |
| blocking_issue | false | false |
| allow_week10e_spec | true | true |

这说明 Phase 1 满足预注册边界：只读 Week9F / Week9I / Week10A / Week7A / Week2 资产，新结果写入 Week10B/C 独立目录。

## 3. Week10B 复盘：Protected Calibration Scan

### 3.1 目标

Week10B 只回答一个问题：

```text
是否存在 hidden calibration / threshold operating point 信号？
```

它复用 Week9F 的 A2 embedding、C0 checkpoint、keyed transform、decoder accept 和 pair-level block ratio，重建 protected score，不依赖不存在的 per-pair score 文件。

### 3.2 Replay Gate

Week10B 成功复现 Week9F baseline：

| 指标 | 值 |
|---|---:|
| baseline_replay_GAR | 0.20328776041666666 |
| baseline_replay_FAR | 0.022435897435897436 |
| baseline_replay_wrong_key_GAR | 0.0 |
| baseline_replay_tolerance_pass | true |
| baseline_replay_pass | true |

这说明 Week10B 的 pair reconstruction / keyed transform / decoder replay 链路可信，可以被 Week10E 继续复用。

### 3.3 Calibration Scan 结果

主要方法结果如下：

| method | holdout GAR | holdout FAR | GAR std | FAR std | wrong-key GAR | 结论 |
|---|---:|---:|---:|---:|---:|---|
| week9f_c0_replay | 0.203288 | 0.022436 | 0.030133 | 0.006518 | 0.000000 | 当前主 baseline |
| logistic_calibration | 0.226400 | 0.023104 | 0.059050 | 0.020013 | 0.000000 | GAR 上升但 FAR 略超 guard |
| fold_source_cohort_norm | 0.226400 | 0.023104 | 0.059050 | 0.020013 | 0.000000 | GAR 上升但 FAR 略超 guard |
| raw_block_ratio | 0.135091 | 0.015091 | 0.103724 | 0.012261 | 0.000000 | 严格 FAR 内但 GAR 下降 |
| tanh_scaling | 0.135091 | 0.015091 | 0.103724 | 0.012261 | 0.000000 | 无增益 |
| source_zscore | 0.064290 | 0.016026 | 0.083026 | 0.016213 | 0.000000 | 无增益 |

最值得注意的是：`logistic_calibration` 和 `fold_source_cohort_norm` 达到 `GAR = 0.2264`，但 `FAR = 0.02310363247863248`，比 `FAR <= 0.023` 的 guard 稍高。因此它们不能算主正信号。

Week10B decision：

```json
{
  "calibration_analysis_only": true,
  "calibration_main_positive_signal": false,
  "calibration_auxiliary_signal": false,
  "best_dev_method": "raw_block_ratio",
  "best_dev_GAR": 0.13509114583333334,
  "best_dev_FAR": 0.015090811965811966,
  "diagnostic_overfit_warning": false,
  "allow_week10e_spec": true
}
```

### 3.4 Week10B 结论

Calibration 不是当前主杠杆。更准确地说：

```text
calibration 能把部分 fold 的 operating point 往正确方向推一点，
但无法在 FAR <= 0.023 下稳定超过 Week9F baseline。
```

因此它不应触发 Week11 训练主线，也不应替代 RASH-KOST。最多作为 Week11/Week12 后处理的记录项保留。

## 4. Week10C 复盘：Hard-Negative / Domain Drift Audit

### 4.1 目标

Week10C 只回答：

```text
错误是否有结构？
```

重点看 source shortcut、hard-negative 聚集、identity-tail 聚集和 fold variance。

### 4.2 Source Classifier

| 指标 | 值 | 含义 |
|---|---:|---|
| embedding_source_auc | 0.7905815972222223 | 连续 A2 表征已有较强 source signal |
| binary_source_auc | 0.8486689814814814 | 二值化后 source signal 更明显 |
| Week9I supplemental embedding_source_auc_mean | 0.997439 | expanded 5-fold 小 CNN 表征几乎强 source-separable，仅作补充诊断 |

关键判断：

```text
binary_source_auc > 0.80
```

因此 `domain_drift_actionable = true`。这不是因为 cross-source false accept 更高，而是因为二值码本身保留了明显 source shortcut。

### 4.3 Domain / Error Summary

| 指标 | 值 |
|---|---:|
| fold GAR std | 0.030133116066035692 |
| fold FAR std | 0.006518371485797774 |
| cross_source_hard_negative_enrichment | 0.125 |
| top5 accepted-impostor endpoint share | 0.6155778894472361 |
| top10pct rejected-genuine endpoint share | 0.597344228804903 |
| accepted_impostor_endpoint_total | 398 |
| rejected_genuine_endpoint_total | 9790 |

Action flags：

```json
{
  "domain_drift_actionable": true,
  "hard_negative_cluster": true,
  "identity_tail_cluster": true,
  "fold_variance_warning": true
}
```

这里要特别区分两件事：

1. `cross_source_hard_negative_enrichment = 0.125`，说明 cross-source pairs 不是 false accept 的主要集中来源。
2. 但 `binary_source_auc = 0.848669`，说明二值化后的表示仍然强烈带有 source 信息。

所以 source consistency / source-balanced sampler 的理由不是“cross-source impostor 特别危险”，而是“最终 bit code 中存在 source shortcut，可能损害 identity-disjoint 泛化”。

### 4.4 Identity Error Concentration

Top identity error rows：

| identity | accepted impostor endpoints | rejected genuine endpoints |
|---|---:|---:|
| current::FVC2004train::train::016 | 80 | 2028 |
| current::FVC2004train::train::033 | 72 | 1432 |
| current::FVC2004train::train::008 | 38 | 1790 |
| current::FVC2004train::train::021 | 28 | 1982 |
| db1::9 | 27 | 36 |
| db1::82 | 19 | 26 |
| db1::13 | 18 | 46 |
| db1::23 | 18 | 46 |

Top 5 identities account for about `61.56%` of accepted-impostor endpoints，超过 `50%` gate，因此 hard-negative cluster 成立。

Top 10% identities account for about `59.73%` of rejected genuine endpoints，也超过 `50%` gate，因此 identity-tail cluster 成立。

这支持后续 Week11 sampler 至少需要：

```text
source-balanced sampling
hard-negative mining
tail identity / quality-aware audit
```

但是否直接加进 R1，需要 Week10E 预注册。R1-minimal 仍应保持最小化，不要一上来把所有模块打开。

## 5. 对 RASH-KOST 后续的含义

### 5.1 对 Week10E

Phase 1 支持进入 Week10E spec：

```text
Week10B allow_week10e_spec = true
Week10C allow_week10e_spec = true
```

Week10E 应重点固化：

1. Week9F native 3-fold replay hard gate；
2. A2 anchor 可读可用；
3. safe split / fold registry 固定；
4. same / impostor / cross-source / hard-negative pair sampler 可构建；
5. wrong-key / no-key evaluator 可用；
6. DB1 final diagnostic-only；
7. DB2 untouched；
8. Week10B/C decision JSON 可被直接消费。

### 5.2 对 Week11-R1

Week10B 没有 calibration 主信号，因此 Week11-R1 不应以 calibration 为核心。

R1 仍建议保持：

```text
A2-preserve + STE stable-code head
L_same + L_imp + L_ent + L_q + L_A2
```

R1 不应默认加入：

```text
local ridge branch
dynamic stored mask
DANN/source adversarial
ranking auxiliary
external teacher
helper metadata
```

### 5.3 对 R2/R3/R4 条件触发

Week10C 给出了后续模块的证据，但这些模块应作为条件触发项：

| 模块 | Week10C 建议 | 理由 |
|---|---:|---|
| hard_negative_mining | true | accepted-impostor endpoints 高度集中 |
| source_balanced_sampler | true | binary_source_auc > 0.80 |
| source_consistency_loss | true | 二值码保留明显 source shortcut |
| quality_filtering | true | rejected genuine endpoints 存在 tail 聚集 |
| tail_identity_weighting | true | tail 聚集叠加 fold variance warning |

执行上建议：

```text
R1-minimal：先不启用这些复杂项，只记录 sampler/diagnostic hooks。
R2/R3/R4：只有 R1 有主信号或辅助信号时，再按 Week10C 证据打开。
```

## 6. 风险与注意事项

1. `logistic_calibration` 的 GAR 接近 `0.23`，但 FAR 超过 guard 很小。这是一个边缘现象，值得记录，但不能作为正信号。
2. Week10C 的 top hard-negative rows 是 sample-pair level，因此同一 identity pair 会多次出现。后续报告可增加 identity-pair dedup 视图，避免表格视觉上被重复采样占满。
3. Week9I supplemental source AUC 接近 1，只能说明 expanded 5-fold 小 CNN 表征 source shortcut 很强，不能用于候选选择。
4. `source_consistency_loss` 有潜在副作用：如果权重过强，会洗掉 identity 信息。因此它不应进入 R1-minimal，只能在 R4 或后续条件触发。
5. `identity_tail_cluster = true` 不等价于应该删除 tail identities。当前更合理的是质量/尾部审计与 sampler weighting，而不是数据剔除。

## 7. 最终结论

Phase 1 达成了它该完成的事情：

```text
1. Week9F replay 链路被重新验证；
2. calibration 没有形成可用主信号；
3. source / hard-negative / identity-tail / fold variance 的结构性问题被确认；
4. Week10E spec 被允许推进；
5. Week11 不应直接训练完整 RASH-KOST，而应先做 R1-minimal。
```

推荐下一步：

```text
进入 Week10E RASH-KOST Feasibility Spec。
```

Week10E 的目标不是训练，而是把 RASH-KOST 进入 Week11 前的硬门写死并验证：

```text
R0 replay 是否可复现；
A2 anchor 是否可用；
fold 体系是否固定；
pair sampler 是否可靠；
wrong-key/no-key evaluator 是否可用；
DB1/DB2 protocol 是否干净。
```

只有 Week10E 通过后，才进入 Week11-R0/R1 Minimal。

## 8. 主要文件索引

| 类型 | 路径 |
|---|---|
| Week10B decision | `bio/newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1/results/week10b_decision.json` |
| Week10B report | `bio/newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1/reports/week10b_protected_calibration_report.md` |
| Week10B score inventory | `bio/newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1/results/pair_score_inventory.csv` |
| Week10B threshold replay | `bio/newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1/results/threshold_replay.csv` |
| Week10C decision | `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1/results/week10c_decision.json` |
| Week10C report | `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1/reports/week10c_hard_negative_domain_drift_report.md` |
| Week10C hard negatives | `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1/results/hard_negative_pairs.csv` |
| Week10C identity map | `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1/results/per_identity_error_map.csv` |
| Week10C source audit | `bio/newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1/results/source_classifier_audit.json` |

