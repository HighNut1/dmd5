# RawBinary-Backbone-TailImprove StageB-Refine

本目录是 `RawBinary-Backbone-TailImprove` 的 `StageB-Refine`。

本阶段目标是训练稳定性修复，不是最终优化。
重点检查：
- `Z0_load_extract_no_train` 是否已经和 Stage A baseline 对齐
- low learning rate / fixed beta / freeze BN / freeze backbone 是否能降低 drift
- embedding preservation / sign preservation 是否能保护 raw binary 与 D4 结构

本阶段不会修改旧目录，不会修改 Final D4，也不会引入 key-conditioned protected template。

输入资源：
- Stage A: `/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageA`
- Stage B: `/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB`
- baseline embeddings:
  - `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
  - `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- checkpoint: `/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth`

输出文件：
- `results/stageB_refine_summary.csv`
- `results/stageB_refine_summary.json`
- `results/stageB_refine_decision_report.json`
- `results/drift_metrics.csv`
- `results/full1024_eval.csv`
- `results/frozen_d4_eval.csv`
- `results/checkpoint_eval_trace.csv`
- `results/best_stable_candidate.json`
- `reports/stageB_refine_report.md`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine
PYTHONDONTWRITEBYTECODE=1 python run_stageB_refine.py
```

是否进入下一阶段的判断：
- 若 `Z0_load_extract_no_train` 不复现：先修 loader / checkpoint / extractor，对齐后再谈训练。
- 若出现 `stable_candidate` 或 `strong_stable_candidate`：可考虑进入 `StageB-Refine-Tail`。
- 若出现 `deploy_candidate`：可考虑进入 `Stage C full training`。

