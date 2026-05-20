# Global Branch Candidate Audit v1 Report

## 1. 目的

本阶段只读复核 `F4_Gated_Fusion_Light_CTM / epoch3` 的 global branch，不训练新模型，不评估 fused output 作为候选。

## 2. 背景

Multi-view fusion v1 的 fused output 没有成功，best fused candidate 为 F2_Gated_Fusion / epoch4，且 fused bit flip 很高。但 F4 epoch3 的 global branch 在 summary 中出现了 global CTM EER=0.07198275862068965 的强信号，因此需要单独复核。

## 3. 输入资源与目标字段

读取 train embedding: `/root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/v1/embeddings/F4_Gated_Fusion_Light_CTM_epoch3/train_embeddings.npz`。读取 test embedding: `/root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/v1/embeddings/F4_Gated_Fusion_Light_CTM_epoch3/test_embeddings.npz`。使用字段: `{"z_global": "z_global", "soft_global": "soft_global", "hard_global": "hard_global", "labels": "labels", "finger_ids": "finger_ids", "paths": "paths", "order_ids": "order_ids"}`。reexported_global_embeddings=False。

## 4. Global branch CTM recheck

global frozen CTM EER=0.07198275862068965，global recomputed CTM EER=0.07198275862068965。matches_summary_global_signal=True。exceeds_main_ctm=True，exceeds_ctm_aware_retrain_v3=True，exceeds_representation_v1_best=True。

## 5. Global branch raw geometry recheck

global gate/allpairs/overlap=0.07758800287356322, 0.09173850574712644, 0.05585937499999982。global_gate_pass=True，global_allpairs_pass=True，global_overlap_pass=True。

## 6. Global branch security recheck

global unknown=2.052545155993432e-05，global revocation=0.40952038764953613。global_unknown_pass=True，global_revocation_pass=True，security_metrics_complete=True。

## 7. Global branch stability recheck

global bit flip vs R0=0.0019246419270833334，high-conf bit flip=0.0，z cosine vs R0=0.9999839663505554。global_bit_flip_pass=True，alignment_method=paths。

## 8. Global vs fused comparison

summary fused CTM=0.0755952380952381，summary fused bit flip=0.38235270182291664。audit global CTM=0.07198275862068965，audit global bit flip=0.0019246419270833334。解释：Fused output failed because the same checkpoint row reports high fused bit_flip_vs_R0 and fused CTM is worse than global. The audited global branch is much more stable than fused if audit_global_bit_flip is far below summary_fused_bit_flip. Therefore the row-level bit_flip in the multi-view summary should be interpreted as fused-output stability, not global-branch stability.

## 9. Candidate decision

candidate_role=strong_global_branch_candidate，candidate_status=candidate。recommend_promote_to_current_best=True。guardrail_failed_reasons=。

## 10. 下一步

recommend_global_branch_replication_v2=true。recommend_guardrail_repair=false。recommend_stop_fusion_direction=true。recommend_back_to_representation_v2=false。

本 audit 复核的目标是 F4_Gated_Fusion_Light_CTM / epoch3 的 global branch，不是 fused output。global CTM 信号已复现：summary=0.07198275862068965，audit=0.07198275862068965。global gate/allpairs/overlap 分别为 0.07758800287356322, 0.09173850574712644, 0.05585937499999982，raw guardrails passed=True。global unknown/revocation 分别为 2.052545155993432e-05, 0.40952038764953613，security guardrails passed=True。global bit flip/high-conf bit flip/z cosine 分别为 0.0019246419270833334, 0.0, 0.9999839663505554，stability guardrails passed=True。global CTM 是否超过 Representation v1 best=True。候选角色为 strong_global_branch_candidate，candidate_status=candidate。与 fused 对比，summary 中 fused bit flip=0.38235270182291664，而 audit global bit flip=0.0019246419270833334，说明上一轮高 bit flip 主要来自 fused output。如果 promote=true，应把 global branch 作为当前最强 deploy candidate，并做独立 replication v2。如果后续复现实验漂移，则回到 representation v2 做稳定性和 CTM 兼容性复核。本轮不建议继续 fused fusion 方向，除非另开稳定性修复实验。
