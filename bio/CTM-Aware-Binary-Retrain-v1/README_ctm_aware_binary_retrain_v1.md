# CTM-Aware Binary Retrain v1

本目录用于运行 CTM-Aware-Binary-Retrain-v1。它是新的 CTM-aware 二值化训练线，不是 margin retrain V4：训练阶段使用 `s = tanh(beta * z_prebinary)` 作为 soft binary，并在 Final-D4 selected bits 上计算 soft weighted Hamming，使训练目标直接对齐 protected-template matching。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train/test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/`
- Final-D4-Freeze CTM resources: `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze`
- BQ-CT extended audit、baseline-vs-best、V3 margin retrain 和 StageA 结果均为只读参考。

## 输出结果

所有新增 checkpoint、embedding、cache、CSV、JSON、plot 和报告都写入本目录。重点文件：

- `results/ctm_mask_audit.csv`: selected bits 和 weights 来源、数量、范围与 fallback 状态。
- `results/ctm_proxy_loss_trace.csv`: 每个训练 batch 的 CTM-aware loss、soft genuine/impostor distance 和 gap。
- `results/ctm_aware_summary.csv`: 每个 checkpoint 的 BQ-CT 指标、guardrail、role 和候选状态。
- `results/best_ctm_aware_candidate.json`: 综合选择出的 best candidate。
- `results/ctm_aware_decision_report.json`: 最终决策 JSON。
- `reports/ctm_aware_binary_retrain_v1_report.md`: 中文阶段报告。

## 运行

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Retrain-v1
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_retrain_v1.py
```

## 解读

先看 `input_resource_audit.json` 确认只读资源是否齐全，再看 `ctm_mask_audit.csv` 确认 selected bits 是否可重建、weights 是否使用 reliability。`ctm_proxy_loss_trace.csv` 用来判断训练代理是否真的生效；`ctm_aware_summary.csv` 和 `guardrail_eval.csv` 用来判断 raw binary geometry、安全门禁和 CTM compatibility 是否同时守住。最终以 `best_ctm_aware_candidate.json` 和报告第 10-11 节为准判断是否超过 V3，以及是否值得做 CTM-Aware-v2。
