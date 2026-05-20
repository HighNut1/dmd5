# StageB-LoaderAlign

本目录是 `StageB-LoaderAlign`，只负责排查 `checkpoint / model loader / embedding extractor / path-order` 是否与 Stage A baseline 对齐。

本阶段不训练，不实现 tail-aware loss，不改旧目录，不改 checkpoint，不改 Final-D4，不把结果写成 final。

输入文件主要来自：

1. `stageA / stageB / stageB_refine` 的只读实现与结果。
2. baseline embedding 目录：
   `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6`
3. frozen D4 文件：
   `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze/*`
4. 全局 checkpoint 搜索根目录：
   `/root/autodl-tmp/cui/bio`

输出文件会写到当前目录下的：

1. `results/embedding_metadata_audit.json`
2. `results/checkpoint_candidates.csv`
3. `results/checkpoint_eval_summary.csv`
4. `results/checkpoint_eval_summary.json`
5. `results/embedding_alignment.csv`
6. `results/path_order_alignment.csv`
7. `results/extractor_variant_eval.csv`
8. `results/best_aligned_candidate.json`
9. `results/loader_align_decision_report.json`
10. `reports/loader_align_report.md`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align
PYTHONDONTWRITEBYTECODE=1 python run_loader_align.py
```

何时可以回到 `StageB-Refine-v2`：

1. `best_aligned_candidate.json` 中 `aligned_candidate_available = true`。
2. `alignment_level` 至少达到 `aligned_minimal`。
3. `full1024_gate_eer`、`frozen_d4_eer`、`bit_flip_vs_R0`、`z_cosine_mean_vs_R0` 达到本阶段门槛。
4. `loader_align_decision_report.json` 中 `recommend_stageB_refine_v2 = true`。

