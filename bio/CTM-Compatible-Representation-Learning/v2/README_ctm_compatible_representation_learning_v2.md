# CTM-Compatible Representation Learning v2

本目录实现 CTM-Compatible Representation Learning v2。它不是新方向搜索，而是围绕 v1 的 G3_ArcFace_SupCon / epoch2 有效点做 guardrail repair 和密集验证，目标是在保留 CTM EER 收益的同时修复 gate/allpairs/overlap。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- baseline test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- 图像数据优先路径: `/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`
- v1 reference: `/root/autodl-tmp/cui/bio/CTM-Compatible-Representation-Learning/v1/results/representation_learning_v1_decision_report.json`
- CTM mask/weights: `/root/autodl-tmp/cui/bio/CTM-Aware-Binary-Head/v3/results/per_bit_quality_target.csv`，只读参考 Final-D4/main CTM 相关资源。

## 输出结果

所有 checkpoint、embedding、cache、CSV、JSON、plot 和报告只写入本目录，不写回任何旧实验目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/CTM-Compatible-Representation-Learning/v2
PYTHONDONTWRITEBYTECODE=1 python run_ctm_compatible_representation_learning_v2.py
```
