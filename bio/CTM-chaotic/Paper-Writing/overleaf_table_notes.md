# Overleaf Table Notes

## 1. LaTeX 表格文件列表

- `table_main_results.tex`
- `table_method_evolution.tex`
- `table_security_metrics.tex`
- `table_binarization_ablation.tex`
- `table_stability_prefix.tex`
- `table_ablation_summary.tex`

## 2. 每张表对应论文哪一节

- `table_main_results.tex` -> Section 5.3 Main Results
- `table_method_evolution.tex` -> Section 5.4 Ablation Studies / Method Evolution
- `table_security_metrics.tex` -> Section 5.3 Main Results / Security Check
- `table_binarization_ablation.tex` -> Section 5.5 Binarization Analysis
- `table_stability_prefix.tex` -> Section 5.4 Ablation Studies / Stability Check
- `table_ablation_summary.tex` -> Section 5.4 Ablation Studies

## 3. Final D4 是否显示为 7.29%

- `table_main_results.tex`：是
- `table_method_evolution.tex`：是
- `table_security_metrics.tex`：是
- `table_binarization_ablation.tex`：是
- `table_stability_prefix.tex`：是

## 4. unknown 是否显示 0.00%

- `table_main_results.tex`：是
- `table_security_metrics.tex`：是
- `table_binarization_ablation.tex`：是
- `table_stability_prefix.tex`：是

## 5. revocation 是否显示 0.409

- `table_main_results.tex`：是
- `table_security_metrics.tex`：是
- `table_binarization_ablation.tex`：是
- `table_stability_prefix.tex`：是

## 6. 是否需要手动调整列宽

- `table_main_results.tex`：建议在 Overleaf 中根据双栏版面手动缩放，必要时使用 `\resizebox{\linewidth}{!}{...}`。
- `table_method_evolution.tex`：通常无需大幅调整，但若双栏较窄，可适度缩放。
- `table_security_metrics.tex`：列较多，建议检查双栏下是否换行。
- `table_binarization_ablation.tex`：中等宽度，一般可直接放入。
- `table_stability_prefix.tex`：行较多，建议关注纵向间距而非横向宽度。
- `table_ablation_summary.tex`：通常可直接使用。

## 7. 是否需要 booktabs

- 若目标是正式论文排版，建议改为 `booktabs` 风格，以提升可读性与审稿观感。
- 当前复制出的版本仍沿用 `\hline`，便于直接粘贴和快速检查。

## 8. 如果不使用 booktabs，当前 tabular 是否可直接复制

- 可以。当前 `tabular` 结构完整，可直接复制到 Overleaf。
- 如果后续统一启用 `booktabs`，建议只做排版层修改，不要改动表内数值。

## 9. 注意不要混用 large_30 / large_100

- 论文主结果默认以 `large_100 stolen-key EER` 为准。
- `large_30` 和 `large_50` 仅用于稳定性与冻结汇总辅助说明，不能替代主指标。
- 在图表标题、caption 和正文中应明确标注是否引用 `large_100`。
