# README Stage1 Threshold Ranking

1. 本目录是 Chaos-Binarization-Improve 的 Stage 1。
2. 本阶段只训练 threshold module，不训练 backbone。
3. 输入来自 frozen iter2 embeddings 和 Stage 0 diagnostics。
4. `results/` 下保存 full1024、frozen D4、recomputed D4、threshold 分析与最终决策文件。
5. 运行方式:

```bash
cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage1-Threshold-Ranking
PYTHONDONTWRITEBYTECODE=1 python run_stage1_threshold_ranking.py
```

6. 主要查看 `results/stage1_summary.csv`、`results/stage1_decision_report.json` 和 `reports/stage1_threshold_ranking_report.md`。
7. 如果 best candidate 同时满足 guardrail，并且 full1024 与 overlap 指标优于 R0，可以继续做 threshold refine；否则优先考虑是否进入 Stage 2。
8. 当前结论: Stage 1 先完成了 R0 门禁复现，因此本轮结果可以作为后续判断的有效参考。 从 full1024 角度看，当前阈值路线出现了可见改善。 从 overlap_proxy 与 tail 指标看，当前方法对 tail overlap 有一定缓解。 Frozen D4 和 recomputed D4 整体没有稳定受益。 unknown-key 与 revocation guardrail 总体保持。 综合来看，更适合转向 Stage 2 Chaos Binary Head 继续推进。 当前没有满足最低标准的 Stage 1 候选。
