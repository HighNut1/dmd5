# RawBinary-Backbone-TailImprove Stage B

本目录是 `RawBinary-Backbone-TailImprove` 的 Stage B。

本阶段实现 tail-aware loss smoke training，并且保持以下限制：

1. 不修改旧目录。
2. 不改 Final D4。
3. 不引入 key-conditioned protected template。
4. 所有 checkpoint、embeddings、cache、results 都只写到本目录。

输入资源：

1. Stage A 输出：
   - `stageA_summary.json`
   - `stageA_decision_report.json`
   - `training_resource_audit.json`
   - `per_bit_quality.csv`
   - `full1024_eval.csv`
   - `frozen_d4_eval.csv`
   - `recomputed_d4_eval.csv`
2. 当前 frozen 主线 train/test embeddings。
3. Final D4 Freeze 的 config / results / manifest / audit。
4. 原始 backbone checkpoint 与旧 dataset 路径。

输出文件：

1. `results/stageB_summary.csv`
2. `results/stageB_summary.json`
3. `results/stageB_decision_report.json`
4. `results/full1024_eval.csv`
5. `results/allpairs_tail_eval.csv`
6. `results/frozen_d4_eval.csv`
7. `results/recomputed_d4_eval.csv`
8. `results/per_bit_quality.csv`
9. `results/hard_negative_report.csv`
10. `results/training_curves.csv`
11. `results/best_stageB_candidate.json`
12. `reports/stageB_report.md`

如何运行：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB
PYTHONDONTWRITEBYTECODE=1 python run_stageB.py
```

如何判断是否进入 Stage C：

1. `R0_eval` 必须先复现 Stage A baseline。
2. 至少要有稳定完成训练、提取 embeddings 并完成评估的 tail-aware 组。
3. 优先看 `full1024_gate_eer`、`allpairs_eer`、`overlap_proxy`、`frozen_d4_stolen_eer`、`unknown_key_eer`、`revocation`。
4. 以 `results/stageB_decision_report.json` 中的 `recommend_stageC_full_training` 为最终准则。
