# RawBinary-Backbone-TailImprove Stage A

本目录是 `RawBinary-Backbone-TailImprove` 的 Stage A。

本阶段只做 baseline reproduction 和 train/eval loop audit，不做 tail-aware loss，不做模型改进，不改 Final D4，也不向旧目录写入任何文件。

输入文件：

1. 当前 frozen 主线 train/test embeddings。
2. Final D4 Freeze 的 config / results / manifest / audit / summary。
3. 训练资源审计时只读读取旧 backbone、dataset、checkpoint、train script 和 data path。

输出文件：

1. `results/input_resource_audit.json`
2. `results/full1024_eval.csv`
3. `results/allpairs_tail_eval.csv`
4. `results/per_bit_quality.csv`
5. `results/frozen_d4_eval.csv`
6. `results/recomputed_d4_eval.csv`
7. `results/training_resource_audit.json`
8. `results/train_smoke_report.json`
9. `results/baseline_reproduction_summary.json`
10. `results/stageA_summary.json`
11. `results/stageA_summary.csv`
12. `results/stageA_decision_report.json`
13. `reports/stageA_report.md`

如何运行：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageA
PYTHONDONTWRITEBYTECODE=1 python run_stageA.py
```

如何判断是否进入 Stage B：

1. `embeddings` 必须成功读取。
2. `full1024 gate EER` 必须在容差内复现。
3. `all-pairs EER` 必须在容差内复现。
4. `frozen D4 large_100 stolen-key EER` 必须在容差内复现。
5. `recomputed D4` 必须可运行。
6. 训练资源最好已定位；train-smoke 可以失败或跳过，但必须有明确原因。
7. 最终以 `results/stageA_decision_report.json` 中的 `stageB_ready` 为准。
