# CTM-Aware Joint Binary Retrain v2

本目录实现 CTM-Aware Joint Binary Retrain v2。它不是 BinaryHead-v4，也不是 V1 的 aligned-embedding proxy；V2 读取真实指纹图像，使用 dataloader 做真实 forward/backward，保存真实模型 checkpoint，再从 checkpoint 导出 train/test embedding 评估。

V2 的目标是验证 V1 proxy 中 J2_layer4_fixed_mask / epoch4 约 0.0654328 的 CTM EER 信号能否转化为真实图像级 layer4 + hash/binary head 训练收益。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- baseline test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- 图像数据优先路径: `/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`
- 旧实验目录只读参考，禁止从旧 BinaryHead、旧 CTM-aware retrain、旧 Joint v1 checkpoint 初始化。

## 输出结果

结果只写入本目录，包含真实 checkpoint、导出的 embedding、dataloader/model/Z0 审计、训练 trace、BQ-CT/CTM/security/guardrail 汇总、候选选择 JSON、图像和报告。

## 如何运行

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Joint Binary Retrain/v2"
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_joint_binary_retrain_v2.py
```
