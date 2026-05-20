# CTM-Aware Proxy-Guided Distillation v1

本目录实现 CTM-Aware Proxy-Guided Distillation v1。它不是 Joint Retrain v3，也不是 BinaryHead-v4；它把 V1 proxy best 的 z/sign 二值表示作为 teacher，让真实图像级模型用 layer4 + hash/binary head 蒸馏学习这个方向。

真实模型只从 aligned checkpoint 初始化，不从 V1/V2 checkpoint 初始化。V1 teacher embedding 只读用于 target。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- baseline test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- teacher: `/root/autodl-tmp/cui/bio/CTM-Aware Joint Binary Retrain/v1/embeddings/J2_layer4_fixed_mask_epoch4`

## 输出结果

本目录输出 teacher audit、真实 checkpoint、真实导出 embedding、训练 trace、distillation trace、CTM/security/guardrail 汇总、图像和报告。所有新增文件只写入本目录。

## 如何运行

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Proxy-Guided Distillation/v1"
PYTHONDONTWRITEBYTECODE=1 python run_proxy_guided_distillation_v1.py
```
