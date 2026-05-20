# README: BQ-CT Extended Audit

## 用途

本目录用于把当前所有关键方法统一放进 BQ-CT 扩展审计框架，生成总表、角色表、guardrail 表、可视化图和完整报告。这里不训练模型、不改 checkpoint，也不改任何旧目录。

## 输入

输入来自以下只读资源：

- `baseline_vs_best_bqct` 的 baseline / best 详细指标
- `Pareto-Analysis` 的 V1.2 主表与决策报告
- `Unknown-Key-Risk-Audit` 的 unknown / fixed-threshold / bootstrap 审计
- `Paper-Results-Finalization` 的最终论文表
- `StageB-Refine-Tail-v2` 的 tail tradeoff summary

## 输出

关键输出包括：

- `results/bqct_extended_master_table.csv`：九个关键方法的 BQ-CT 总表
- `results/bqct_guardrail_table.csv`：每个方法的 guardrail pass/fail
- `results/bqct_role_table.csv`：每个方法在 BQ-CT 中的角色
- `results/bqct_dimension_matrix.csv`：方法 × 维度 的可视化评分矩阵
- `results/bqct_method_ranking.csv`：方法排序与保留理由
- `results/bqct_extended_decision_report.json`：机器可读决策摘要
- `reports/bqct_extended_audit_report.md`：完整解释性报告

## 运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/bqct_extended_audit
PYTHONDONTWRITEBYTECODE=1 python run_bqct_extended_audit.py
```

## 如何解读结果

- `master table` 是总入口。每行一个方法，先看 stolen-key EER、unknown-key EER、revocation、overlap、bit flip、safe_feasible 与 deploy_feasible。
- `role table` 用于回答“这个方法在整条故事线里扮演什么角色”。Main CTM 是 `deploy_quality`，PostLow 是 `low_eer_but_unstable`，FreezeBN 与 Rank+Imp 是 safe frontier，插值点与 Ultra-light Tail 是 tradeoff evidence。
- `guardrail table` 用于快速定位一个方法为什么不能成为最终 deploy candidate。
- `dimension matrix` 只用于可视化，不替代最终判断。

## 报告位置

完整报告在 `reports/bqct_extended_audit_report.md`。

## 最重要的指标

最重要的不是单一 EER，而是以下组合：

- authentication：`stolen_key_eer`、`full1024_gate_eer`、`allpairs_eer`、`overlap_proxy`
- security：`unknown_key_eer`、`fixed_unknown_far`、`revocation`
- stability：`bit_flip_vs_baseline`
- CTM compatibility：`selected_bit_quality_gap`、`weighted_hamming_gap`
- final decision：`safe_feasible`、`deploy_feasible`、`bqct_role`

## 后续新二值化方法如何加入

如果后续加入新的二值化方法，建议先把它整理成与 `bqct_extended_master_table.csv` 相同的字段，再跑同样的 guardrail、role 与 dimension 逻辑。比较时不能只看 EER，必须同时对照 raw baseline 和 Main CTM，并判断它是否进入 safe feasible frontier、是否具备 deploy 资格。
