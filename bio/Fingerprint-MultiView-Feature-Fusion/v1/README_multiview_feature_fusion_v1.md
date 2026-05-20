# Fingerprint Multi-View Feature Fusion v1

本目录实现 Fingerprint Multi-View Feature Fusion v1。它不是严格多模态 biometric fusion，因为输入只有同一张指纹图像；这里称为 single-modal multi-view feature fusion。

## 方法

同一张指纹图像同时输入 global full-image branch 和 local patch branch。global branch 学整张指纹的身份表征，local branch 用 center/upper-left/upper-right/lower-left/lower-right patch 学局部脊线与纹理细节。随后在 feature/z 层做 concat 或 gated fusion，输出统一的 1024-d `z_fused`，再做 binary 与 CTM 评估。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- baseline test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- 图像优先路径: `/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`
- CTM selected bits/weights: `/root/autodl-tmp/cui/bio/CTM-Aware-Binary-Head/v3/results/per_bit_quality_target.csv`

## 输出结果

所有新增脚本、checkpoint、embedding、cache、CSV、JSON、plot 和报告只写入本目录，不写回旧实验目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/v1
PYTHONDONTWRITEBYTECODE=1 python run_multiview_feature_fusion_v1.py
```
