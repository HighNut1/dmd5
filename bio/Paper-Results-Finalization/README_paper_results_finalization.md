# Paper-Results-Finalization

本目录用于 `Paper-Results-Finalization`，目标是在不训练模型、不重新评估模型、不修改任何旧实验目录的前提下，把已经收口的主结果、Pareto 分析、unknown-key audit 和 RawBinary tradeoff 结果整理成论文可用材料。

## 本目录原则

- 不训练模型
- 不重新评估模型
- 不生成 checkpoint
- 不修改任何旧目录
- 只在本目录内生成表格、图片、报告、LaTeX 片段和论文草稿

## 输入资源

只读输入主要来自：

- `Pareto-Analysis` 的 `V1.2` 主表、decision report、final candidate table、Tail-v2 tradeoff summary、报告和图
- `Unknown-Key-Risk-Audit` 的 summary、bootstrap CI、fixed-threshold audit、decision report 和报告
- `CTM-chaotic` 的 paper tables 和 `Final-D4-Freeze` 结果摘要
- `RawBinary-Backbone-TailImprove/stageA` 的 baseline 摘要
- `RawBinary-Backbone-TailImprove/stageB_refine_tail_v2` 的 decision report、append 和报告

## 输出表格

主要输出 CSV 包括：

- `results/final_master_results.csv`
- `results/final_candidate_table.csv`
- `results/main_ctm_comparison_table.csv`
- `results/pareto_key_points_table.csv`
- `results/unknown_key_audit_table.csv`
- `results/rawbinary_tradeoff_table.csv`
- `results/figure_manifest.csv`
- `results/paper_results_decision_report.json`

## 输出图片

主要输出图片包括：

- `figures/fig1_method_framework.png`
- `figures/fig2_main_ctm_comparison.png`
- `figures/fig3_auth_vs_unknown_pareto.png`
- `figures/fig4_overlap_vs_ctm_tradeoff.png`
- `figures/fig5_bitflip_vs_ctm.png`

## 输出报告

- `reports/final_results_report.md`
- `reports/paper_storyline.md`
- `reports/experiment_narrative.md`
- `reports/submission_readiness_checklist.md`

## 运行方式

```bash
cd /root/autodl-tmp/cui/bio/Paper-Results-Finalization
PYTHONDONTWRITEBYTECODE=1 python run_paper_results_finalization.py
```

## 如何使用 LaTeX 表格

- `latex/table_main_ctm_comparison.tex`
- `latex/table_pareto_key_points.tex`
- `latex/table_unknown_key_audit.tex`
- `latex/table_rawbinary_tradeoff.tex`

这些文件不是完整 LaTeX 文档，而是可直接 `\input{}` 到论文主文中的 table 环境。

`latex/figure_include_snippets.tex` 提供了对应 figure 的 `\includegraphics` 片段。

## 如何使用 paper_draft

`paper_draft/` 下提供了英文摘要、引言、方法、实验、讨论、结论和总纲草稿。建议把它们当作论文初稿骨架，而不是最终定稿；后续仍需补 Related Work、数据集细节、目标 venue 风格适配和英文润色。

