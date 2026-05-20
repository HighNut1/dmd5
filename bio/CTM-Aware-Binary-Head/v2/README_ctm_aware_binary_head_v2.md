# CTM-Aware Binary Head v2

本目录实现 CTM-Aware-Binary-Head-v2。V2 不是 V1 的 prebinary passthrough，也不是继续 loss-only retrain；它在 frozen backbone feature 之后接入 residual-safe feature-level Binary Head，显式输出 `z_base`、`delta_z`、`z_raw`、per-bit reliability 和 global per-bit threshold `tau`。

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Head/v2
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_head_v2.py
```

## 输入资源

唯一模型初始化 checkpoint 是 aligned checkpoint：

`/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`

V2 只读 baseline embeddings、BinaryHead-v1、CTM-aware retrain v1/v2/v3、Final-D4、BQ-CT audit 和 StageA baseline 结果。所有新脚本、cache、checkpoint、embedding、CSV、JSON、plot 和 report 只写入本目录。

## 输出解读

- `results/feature_extractor_audit.json`: 记录 backbone feature extractor 和 original hash head 是否定位成功，以及真实 hash 输出与 baseline-aligned `z_base` 的差异。
- `results/feature_head_architecture_audit.json`: 记录 feature-level residual Binary Head 结构、`alpha`、`tau`、reliability head 和 Z0 对齐策略。
- `results/initialization_audit.json`: 检查 original hash head 复制、residual adapter zero init、`alpha` 初值、`tau=0` 和 reliability prior。
- `results/z0_reproduction_report.json`: R0/Z0 门禁结果。若 Z0 不通过，F1-F6 不继续训练。
- `results/delta_z_metrics.csv`: residual adapter 的 `delta_z_abs_mean`、`z_shift_abs_mean`、`z_cosine_vs_zbase` 和 alpha 稳定性。
- `results/tau_metrics.csv`: per-bit threshold 的均值、最大值、标准差和 selected bits 上的幅度。
- `results/reliability_metrics.csv`: reliability 与 per-bit quality/CTM weights 的相关性，以及 collapse 状态。
- `results/recomputed_ctm_probe.csv`: 对 best/top safe checkpoint 的 frozen vs recomputed CTM probe。
- `results/ctm_aware_binary_head_v2_summary.csv`: 每个 checkpoint 的 BQ-CT、security、delta、tau、reliability 和 guardrail 总表。
- `results/best_binary_head_v2_candidate.json`: 按综合规则选择出的 best candidate。
- `results/binary_head_v2_decision_report.json`: 最终机器可读决策，包含是否建议 BinaryHead-v3、是否关闭 tau、是否关闭 residual adapter、是否做 recomputed CTM followup。
- `reports/ctm_aware_binary_head_v2_report.md`: 人读报告，回答 feature-level head 是否接入、Z0 是否无损、residual/reliability/tau 是否有效稳定、是否超过 BinaryHead-v1 和 CTM-aware v3 deploy 点。

## 设计要点

V2 使用真实 frozen backbone feature 训练 `residual_adapter` 和 `reliability_head`。为了让 Z0 严格无损，`z_base` 使用 baseline-aligned original z_prebinary 作为 anchor，同时审计 `z_base_model=original_hash_head(feature)` 与 anchor 的差异。训练时 residual 更新发生在 feature-level：`z_raw = z_base + alpha * delta_z`，其中 residual adapter zero init，`alpha` near-zero init，`tau` 初始化为 0。
