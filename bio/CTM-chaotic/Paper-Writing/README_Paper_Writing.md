# README Paper Writing

本目录用于 CTM-chaotic 项目的写作准备阶段，只负责整理 frozen 结果、做一致性检查、生成图表草稿与汇报材料，不包含任何新实验。

## 1. 目录定位

- 本目录专用于 `Paper-Writing-Prep`。
- 不训练模型，不重跑实验，不重算 EER，不重新定义 final candidate。
- 所有新增脚本、报告、图和汇总文件都只写入本目录。

## 2. 输入来源

- `Paper-Results`：提供主表、LaTeX、plot data 与 paper 结果汇总。
- `Final-D4-Freeze`：提供冻结后的 Final D4 参数与最终数值口径。
- 本阶段只读这些目录中的 CSV、JSON、MD、TEX，不修改任何旧结果文件。

## 3. 输出内容

- 一致性检查：`results/numeric_consistency_report.csv`、`results/numeric_consistency_report.json`
- Final D4 参考值：`results/final_d4_reference_values.json`
- 中文阶段报告：`draft_report_zh.md`
- 论文结构大纲：`draft_paper_outline.md`
- 方法说明：`method_description.md`
- 实验分析：`experiment_results_analysis.md`
- 图计划与 PPT：`figures_plan.md`、`ppt_outline.md`
- Overleaf 说明：`overleaf_table_notes.md`
- 绘图脚本与输出图：`scripts/plot_paper_figures.py`、`figures_for_paper/`

## 4. 如何运行

- 运行完整写作准备流程：

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/Paper-Writing/run_paper_writing_prep.py
```

- 单独重画论文图：

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/Paper-Writing/scripts/plot_paper_figures.py
```

## 5. 关键结论

- Final D4 是当前唯一冻结的最终主方案。
- Final D4 的 `large_100` stolen-key EER 为 7.29%。
- unknown-key EER 为 0.00%。
- revocation 为 `0.409`。
- hard-binary CTM 被保留为当前主方案。
- KC-NCT 不保留为主认证方案。

## 6. 下一步建议

- 推荐后续工作为 `RawBinary-TailImprove` 或 `SoftBinary-TailImprove`。
- 重点优化 raw binary 的 tail error、genuine bit flip 与 impostor separation。
- 在不改变当前 frozen Final D4 结论的前提下，观察更强原始模板接入后 stolen-key EER 是否继续下降。
