# Global Branch Candidate Audit v1

本目录用于只读复核 `F4_Gated_Fusion_Light_CTM / epoch3` 的 global branch 单独输出。它不是 fusion v2，不训练新模型，也不把 fused output 作为候选。

复核原因：Multi-view fusion v1 的 fused output 没有成功，但同一 checkpoint 的 global branch 在 summary 中出现了 CTM EER 0.0719828 的强信号，需要单独重新计算 CTM/security/stability/guardrails。

## 输入资源

- v1 summary / decision / report
- v1 embeddings: `F4_Gated_Fusion_Light_CTM_epoch3/train_embeddings.npz` 和 `test_embeddings.npz`
- R0 baseline embeddings
- Final-D4 / StageA CTM 评估资源

## 输出结果

所有 audit CSV、JSON、报告只写入本目录，不写回 v1 或任何旧目录。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_audit_v1
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_audit_v1.py
```
