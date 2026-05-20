# CTM-Aware Binary Retrain v3

本目录用于运行 CTM-Aware-Binary-Retrain-v3。V3 是 CTM-aware hard/tail 训练后的 guardrail repair，不是扩大训练：目标是在保留 V2 weighted Hamming gap 收益的同时，把 full1024 gate、all-pairs 和 overlap proxy 修回 deploy guardrail。

V2 已证明 hard-pair / tail-aware CTM proxy 有效，tail gap、weighted Hamming gap 和 selected-bit quality 都提升；但 V2 best `H5_tail_gap_no_preserve_diagnostic / batch8` 没有 deploy，主要失败在 gate/allpairs/overlap。V3 因此尝试更弱 tail loss、弱 high-confidence preserve、selected high-confidence preserve，以及 batch3-12 的密集早停窗口。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/`
- CTM-aware v2/v1 summaries and mask audits, Final-D4 resources, BQ-CT audits, BQCT margin V3 results, StageA baseline results, all read-only.

## 输出结果

- `results/input_resource_audit.json`: 输入资源审计。
- `results/ctm_mask_audit.csv`: selected bits / weights 来源与统计。
- `results/preserve_trace.csv`: high-confidence preserve 和 selected preserve 的 batch trace。
- `results/tail_gap_trace.csv`: tail gap、p90/p10 和 tail loss。
- `results/ctm_aware_v3_summary.csv`: 每个 checkpoint 的 BQ-CT、guardrail、role 和距离。
- `results/best_ctm_aware_v3_candidate.json`: 综合选择出的 best candidate。
- `results/ctm_aware_v3_decision_report.json`: 最终决策 JSON。
- `reports/ctm_aware_binary_retrain_v3_report.md`: 中文阶段报告。

## 运行

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Retrain/v3
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_retrain_v3.py
```

## 解读

先看 `input_resource_audit.json` 和 `ctm_mask_audit.csv` 确认 R0/Z0、selected bits 和 weights 是否可靠。`preserve_trace.csv` 判断 preserve 是否实际作用在 high-confidence / selected high-confidence bits 上，`tail_gap_trace.csv` 判断 hard-tail 收益是否保留。最终以 `ctm_aware_v3_summary.csv`、`guardrail_eval.csv`、`best_ctm_aware_v3_candidate.json` 和报告第 5-11 节判断 guardrail repair 是否形成 deploy-feasible candidate，以及是否需要 V4 stability。
