# Global Branch Replication v2

本目录用于复现 F4 global branch 强候选。它不是 fusion v2：local/fused 只作为训练辅助和诊断，deploy candidate 只看 global branch。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- R0 train/test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6`
- Final-D4 / StageA CTM resources
- 只读参考：Fusion v1 summary 与 global branch audit v1

## 输出结果

所有 checkpoint、embedding、CSV、JSON、plot 和报告只写入本目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_replication_v2
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_replication_v2.py
```
