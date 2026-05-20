# StageB-Refine-Tail

本目录用于从 `stageB_freezebn_v3` 的 `Trace_S4_like_batch20` 出发，做非常轻量的 tail-aware 微调验证。

本阶段特点：

1. 初始化点固定为 `stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth`。
2. 目标是尝试继续压 `gate / overlap / recomputed D4`，同时守住 `frozen D4 / unknown / revocation / bit flip`。
3. 全程保持 `freeze BN`、`beta fixed=1.0`、短步数、轻量 tail 权重。
4. 不修改旧目录，只在当前 `stageB_refine_tail` 下写入脚本、checkpoint、embeddings、cache、results。
5. D4 selected-bit preservation 会优先读取 `Final-D4-Freeze` 资源；如果审计 CSV 只有聚合统计，则回退到冻结选择器重建 selected-bit 频率分布。

输入资源：

1. `stageB_loader_align/results/best_aligned_candidate.json`
2. `stageB_loader_align/results/loader_align_decision_report.json`
3. `stageB_freezebn_v3/results/stageB_freezebn_v3_summary.csv`
4. `stageB_freezebn_v3/results/checkpoint_trace_eval.csv`
5. `stageB_freezebn_v3/results/best_freezebn_candidate.json`
6. `stageB_freezebn_v3/results/stageB_freezebn_v3_decision_report.json`
7. baseline train/test embeddings
8. Final D4 frozen files

输出文件：

1. `results/stageB_refine_tail_summary.csv`
2. `results/stageB_refine_tail_summary.json`
3. `results/checkpoint_trace_eval.csv`
4. `results/drift_metrics.csv`
5. `results/d4_selected_bit_drift.csv`
6. `results/full1024_eval.csv`
7. `results/allpairs_tail_eval.csv`
8. `results/frozen_d4_eval.csv`
9. `results/recomputed_d4_eval.csv`
10. `results/training_curves.csv`
11. `results/hard_negative_report.csv`
12. `results/best_tail_candidate.json`
13. `results/stageB_refine_tail_decision_report.json`
14. `reports/stageB_refine_tail_report.md`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine_tail
PYTHONDONTWRITEBYTECODE=1 python run_stageB_refine_tail.py
```

如何判断下一步：

1. 如果 `Z0_aligned_no_train` 失败，回到 LoaderAlign。
2. 如果 `B20_init_eval` 失败，回到 StageB-FreezeBN-v3。
3. 如果出现 `deploy_candidate`，才考虑进入 `StageC small full training`。
4. 如果只有 `safe/strong tail candidate`，但轻量 tail 组确实优于 B20，可进入 `StageB-Refine-Tail-v2`。
5. 如果 tail 组整体没有优于 B20，建议停止继续叠加 tail refine。
