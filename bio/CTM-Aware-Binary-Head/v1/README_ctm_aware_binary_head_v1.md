# CTM-Aware Binary Head v1

本目录实现 CTM-Aware-Binary-Head-v1。它不是继续做 loss-only retrain，而是在 aligned backbone 后增加显式 Binary Head，使模型输出 `z_raw`、`tau`、`z_shifted`、`soft_binary`、`hard_binary`、`reliability` 和 `reliability_logits`。

所有脚本、checkpoint、embedding、cache、CSV、JSON、图片和报告都写入本目录。旧实验目录仅作为只读输入资源。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train/test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/`
- CTM resources: `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze`
- BQ-CT / StageA / CTM-aware retrain / margin retrain 结果表，均只读。

## 运行方式

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Head/v1
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_head_v1.py
```

运行开始会打印 mode line：

```text
CTM-AWARE-BINARY-HEAD-V1 MODE: model-level binary head with bit reliability and learnable per-bit threshold; BQ-CT guarded; no old-directory writes.
```

## 输出解读

- `results/input_resource_audit.json`: 记录所有只读输入资源的 loaded/missing 状态。
- `results/binary_head_architecture_audit.json`: 记录 Binary Head 结构、tau 约束、beta 设置和 z_head 初始化来源。
- `results/initialization_audit.json`: 检查 z_head 是否复制原 hash head、tau 是否为 0、reliability 是否来自 per-bit/CTM prior。
- `results/z0_reproduction_report.json`: 训练前 R0/Z0 门禁，重点看 `bit_flip_vs_R0`、`z_cosine_mean_vs_R0` 和 raw gate/allpairs/overlap 是否复现。
- `results/ctm_mask_audit.csv`: selected bits、weights 和 fallback 状态。
- `results/per_bit_quality_target.csv`: 1024 维 reliability supervision target。
- `results/tau_metrics.csv`: 每个训练 batch 的 tau 均值、最大值、selected tau 等。
- `results/reliability_metrics.csv`: reliability 与 per-bit quality / CTM weight 的相关性及 collapse 状态。
- `results/bqct_checkpoint_eval.csv`: 每个 checkpoint 的完整 BQ-CT 评估。
- `results/ctm_aware_binary_head_v1_summary.csv`: 候选选择用总表。
- `results/best_binary_head_candidate.json`: best checkpoint 及选择理由。
- `results/binary_head_v1_decision_report.json`: 最终决策 JSON，包含是否建议 BinaryHead-v2、是否关闭 tau、是否只保留 reliability followup。
- `reports/ctm_aware_binary_head_v1_report.md`: 人读报告，回答 Binary Head 是否无损复现、reliability 是否有效、tau 是否稳定、是否超过 CTM-aware v3 deploy point。

## 实现说明

为了让 Z0 严格无损，本阶段采用 `baseline_prebinary_passthrough`：aligned checkpoint 仍作为唯一模型初始化来源，原模型已经对齐好的 1024-d `z_prebinary` 被包装为 Binary Head 输入，`z_head` 初始化为 identity passthrough。随后所有 B1-B6 训练都在这个冻结 prebinary cache 上执行。这样符合“原模型已有 1024-d z_prebinary 时优先包装该输出”的约束，同时避免重新跑图像提特征造成 near-zero bit flip。
