# Baseline vs Best BQ-CT Audit

本目录用于对 `Raw 1024-bit Hard-binary Baseline` 与 `Reliability-aware Chaotic CTM` 做 BQ-CT 审计。  
本轮不训练模型，不改 checkpoint，不改旧目录结果，只做只读读取与新评价体系下的对比分析。

## 输入

- StageA raw baseline 结果：gate / all-pairs / per-bit quality / frozen D4 reference
- Final D4 frozen CTM 结果：final metrics、manifest、selected-bit audit
- Pareto / Unknown-Key / Paper finalization 结果：用于语义解释与最终 guardrail 结论
- train/test embeddings：用于缺失项补算与 selected-bit 诊断重建

## 输出

- `results/`：指标表、comparison、dimension summary、decision report
- `plots/`：baseline vs best、global vs selected 等图
- `reports/baseline_vs_best_bqct_report.md`：完整报告
- `README_baseline_vs_best_bqct.md`：本说明文件

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct
PYTHONDONTWRITEBYTECODE=1 python run_baseline_vs_best_bqct.py
```

## 如何解读结果

- 先看 `results/baseline_vs_best_bqct_comparison.csv`，确认 raw baseline 与 best CTM 在每个 BQ-CT 指标上的关系。
- 再看 `results/global_vs_selected_bit_quality.csv`，确认 selected bits 是否真的优于 global average，或者是在哪些维度做了取舍。
- 最后看 `results/bqct_decision_report.json` 与 `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct/reports/baseline_vs_best_bqct_report.md`，理解为什么最终结论不是由单一 EER 决定。

## 哪些指标最重要

- `stolen_key_eer`：最终 protected-template 认证质量
- `unknown_key_eer` / `fixed_unknown_far` / `revocation`：安全与可取消性
- `bit_flip_vs_baseline` / `selected_bit_drift`：结构稳定性
- `near_zero_ratio_010` / `selected_bit_near_zero_ratio_010`：二值边界裕量
- `selected_bit_quality_gap` / `weighted_hamming_gap`：best CTM 优势的主要解释变量

## 报告位置

- `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct/reports/baseline_vs_best_bqct_report.md`
