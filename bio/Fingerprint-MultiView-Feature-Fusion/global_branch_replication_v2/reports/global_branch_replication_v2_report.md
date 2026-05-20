# Global Branch Replication v2 Report

## 1. 目的

本阶段复现 F4 global branch 强候选，只把 global branch 作为 deploy target。local/fused 仅作为训练辅助和诊断。

## 2. 背景

Fused output 在 multi-view fusion v1 中失败，但 global branch audit v1 通过：global CTM EER=0.07198275862068965，且 raw/security/stability guardrails 全部通过。

## 3. R0/Z0 复现

R0 reproduced=True。Z0 reproduced=True。

## 4. R1 F4 exact multi-seed replication

- seed 20260520: best epoch3.5 CTM=0.07120279146141215 role=effective_global_progress strong_count=0
- seed 20260521: best epoch3.5 CTM=0.07284482758620689 role=not_candidate strong_count=0
- seed 20260522: best epoch3 CTM=0.0727832512315271 role=not_candidate strong_count=0

## 5. R2 global-only control

- seed 20260520: best epoch2 CTM=0.07229064039408867 role=effective_global_progress

## 6. R3 stability repair

R3 未运行；本轮 R1 没有触发“CTM 好但 stability/gate 不稳定必须修复”的条件，或已由候选选择直接给出结论。

## 7. Best global candidate

best=R1_F4_exact_replication / seed 20260520 / epoch3.5，role=effective_global_progress，CTM=0.07120279146141215，gate/allpairs/overlap=0.07770653735632184, 0.09195402298850575, 0.05859375，unknown/revocation/bitflip=0.0, 0.41316451504826546, 0.002193196614583333。

## 8. Mechanism analysis

R0 genuine mean=0.2629057466983795，candidate genuine mean=0.26272088289260864。R0 impostor mean=0.4685870409011841，candidate impostor mean=0.4684722423553467。genuine p95 before/after=0.39067382812499996/0.3916015625，impostor p5 before/after=0.333984375/0.3330078125。raw allpairs EER 有小幅改善，但 raw tail p95/p5 并不能解释 deploy readiness；CTM weighted selected-bit gap 从 R0 约 0.289138 提升到 0.289320，主要来自 selected genuine distance 下降，同时有更小的 impostor distance 上升。

## 9. Global vs fused diagnostic

Fused/local 不参与候选选择。上一轮 fused 的高 bit flip 已由 audit 证明不是 global branch 问题；本阶段继续建议停止 fused fusion 方向。

## 10. 与之前结果对比

- main CTM 0.0728933
- CTM-aware retrain v3 0.0726913
- Representation v1 best 0.0721264
- audited F4 global 0.0719828
- replication v2 best 0.07120279146141215

## 11. 结论与下一步

- recommend_promote_to_final_candidate: false
- recommend_more_seed_replication: false
- recommend_mechanism_writeup: false
- recommend_stop_fused_fusion: true
- recommend_back_to_representation_v2: true

本阶段只选择 global branch，fused/local 只用于辅助训练和诊断。F4 global candidate 的复现状态为 best_role=effective_global_progress，best CTM=0.07120279146141215。R1 三个 seed 中 strong seed 数为 0/3，多 seed 稳定=False。best 是否超过 Representation v1 best=True。gate/allpairs/overlap 为 0.07770653735632184, 0.09195402298850575, 0.05859375，raw guardrails=False。unknown/revocation/bit flip 为 0.0, 0.41316451504826546, 0.002193196614583333，security/stability guardrails=True/True。global-only control competitive=True。local/fusion auxiliary helped=True，判断依据是 R1 best CTM 与 R2 best CTM 的相对关系。recommend_promote_to_final_candidate=False。无论是否 promote，fused fusion 方向仍建议停止，因为 deploy target 只来自 global branch。
