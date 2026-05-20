# Unknown-Key Risk Audit

本目录是 `Unknown-Key-Risk-Audit`，用于专门复核 Pareto-Analysis V1 中低 EER 后处理点的 unknown-key 安全风险。

本阶段不训练模型，不生成 checkpoint，不修改任何旧实验目录，也不改写 Pareto-Analysis 原文件。

这里只做：

- 结果源审计
- unknown-key score / summary 复现
- fixed-threshold FAR 审计
- bootstrap 区间分析
- risky pair 分析
- 图表与报告生成

输入资源主要来自：

- `Pareto-Analysis/results/pareto_master_table.csv`
- `CTM-chaotic/Final-D4-Freeze`
- `Chaos-Binarization-Improve/Stage2-BinaryHead`
- `Chaos-Binarization-Improve/Stage2-Refine`
- `RawBinary-Backbone-TailImprove/stageA`
- `RawBinary-Backbone-TailImprove/stageB_freezebn_v3`
- `RawBinary-Backbone-TailImprove/stageB_refine_tail`

输出文件包括：

- `results/unknown_source_audit.json`
- `results/method_audit_targets.csv`
- `results/unknown_score_summary.csv`
- `results/fixed_threshold_audit.csv`
- `results/bootstrap_unknown_ci.csv`
- `results/unknown_audit_summary.csv`
- `results/unknown_audit_decision_report.json`
- `reports/unknown_key_audit_report.md`

如果 score-level records 能成功重建，还会额外生成：

- `results/unknown_score_records.csv`
- `results/unknown_quantile_summary.csv`
- `results/risky_pairs_report.csv`
- `plots/*.png`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/Unknown-Key-Risk-Audit
PYTHONDONTWRITEBYTECODE=1 python run_unknown_key_audit.py
```

结果解读建议：

1. 先看 `results/unknown_audit_decision_report.json` 的 `postlow_unknown_risk_status`。
2. 再看 `results/fixed_threshold_audit.csv` 中 PostLow 的 `fixed_unknown_far`。
3. 然后结合 `results/bootstrap_unknown_ci.csv` 判断风险是稳定超标还是仅在 guardrail 附近波动。
4. 最后参考 `reports/unknown_key_audit_report.md` 与 `plots/` 中的分布图，理解 unknown 风险与 bit flip / overlap / all-pairs 变差的关系。
