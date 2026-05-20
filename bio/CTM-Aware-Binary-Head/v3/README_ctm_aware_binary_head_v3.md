# CTM-Aware Binary Head v3

本目录实现 CTM-Aware-Binary-Head-v3。V3 是 moderate-free feature-level Binary Head probe：在 V2 安全接入的基础上，不再过度保守，而是在 BQ-CT、安全和稳定性 guardrail 下放大 residual、tau、reliability 以及 original hash head last layer 的自由度。

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Head/v3
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_head_v3.py
```

## 输入资源

唯一模型初始化 checkpoint 是 aligned checkpoint：

`/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`

V3 只读 baseline embeddings、BinaryHead-v1/v2、CTM-aware retrain v3、Final-D4、Binary-Quality-Evaluation 和 StageA baseline 结果。所有新脚本、cache、checkpoint、embedding、CSV、JSON、plot 和 report 只写入本目录。

## 输出结果

- `results/input_resource_audit.json`: 输入资源加载与缺失审计。
- `results/z0_reproduction_report.json`: R0/Z0 门禁结果。
- `results/training_config_table.csv`: G1-G6 的 alpha、tau、hash head、loss 和学习率配置。
- `results/checkpoint_trace.csv`: batch 级 loss、pair、delta、tau、reliability 日志。
- `results/delta_z_metrics.csv`: residual 是否真正放大的核心证据。
- `results/tau_metrics.csv`: tau 是否真正发挥作用的核心证据。
- `results/reliability_metrics.csv`: weak/no supervision 下 reliability 是否脱离 prior。
- `results/bqct_checkpoint_eval.csv`: 每个 checkpoint 的 BQ-CT、security、stability 和 structure 指标。
- `results/recomputed_ctm_probe.csv`: frozen vs recomputed CTM probe。
- `results/binary_head_v3_summary.csv`: 候选选择总表。
- `results/best_binary_head_v3_candidate.json`: 综合选择的 best checkpoint。
- `results/binary_head_v3_decision_report.json`: 最终决策 JSON。
- `reports/ctm_aware_binary_head_v3_report.md`: 人读报告，回答是否超过 V1/V2/CTM-aware v3 deploy，以及是否建议 V4 或停止 Binary Head 线。

## 设计要点

Z0 仍使用 baseline-aligned `z_base` anchor 保证无损复现。G1-G6 训练和导出使用 `z_base=original_hash_head(feature)`，因此 residual adapter 和 hash head last layer 的变化会真实进入二值空间。V3 的重点不是只追求最低 EER，而是观察 moderate freedom 是否能在 guardrail 下产生可部署候选，或至少暴露结构上限与需要 guardrail repair 的方向。
