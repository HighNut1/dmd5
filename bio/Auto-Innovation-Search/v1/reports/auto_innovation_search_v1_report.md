# Auto-Innovation Search v1 Report

## 1. 目的
本阶段让 Codex 基于已有实验自动审计失败边界、提出新方法，并完成实现、评估与报告。全程不训练模型，不修改 backbone/hash head/z_global/hard binary。

## 2. Prior experiment audit
当前 frozen main CTM EER=0.07289326765188835，unknown=0，revocation≈0.409。最低 diagnostic EER 来自 global replication，约 0.07120279146141215，但既有报告显示低 EER 点常撞 raw overlap/allpairs 或安全边界。
主要失败模式是 raw geometry 牺牲、multi-mask union coverage 过高、revocation 下降、fused template bit flip 不稳定，以及单一 global training 接近 Pareto 边界。

## 3. Exact baseline reproduction
Exact Final-D4 baseline reproduced=True。复现 EER=0.07289326765188835，AUC=0.976899695050434，unknown=0.0，revocation=0.409041745364666。

## 4. Candidate method proposals
本轮自动提出 5 个候选：SEC-QEC-CTM、Revocation-Aware Controlled-Pool MultiMask、Bit-Cluster Region/Quality Hybrid CTM、Confidence-Gated Two-Stage CTM、Pareto-Constrained Score Calibration。最终选择 SEC-QEC-CTM。

## 5. Selected method design
SEC-QEC-CTM 以 exact Final-D4 per-user CTM 为 base，在 train set 上识别 near-threshold false accept/false reject 与 hard pairs，为每个 bit 计算 quality/error/separation/stability/revocation 联合纠错分数。辅助 mask 只以 K=2 形式参与，并通过 max union coverage 约束避免 v1 multi-mask 的覆盖膨胀。

## 6. Implementation
实现配置数=21。alpha 从 [0.05..0.25] 中只用 train 选择。test set 只用于最终评估。未训练模型，未改变 binary。

## 7. Results
最佳候选 SEC_QEC_Gaux64_pool256_union0p75：EER=0.0767832512315271，unknown=0.0，revocation=0.4069062384963036，AUC=0.9767158261005552，union=0.75，storage=2。

## 8. Error pair analysis
baseline FA/FR=441/16，candidate FA/FR=469/16，net_error_change=28。

## 9. Security and Pareto analysis
security_guardrails_passed=True，beats_main_ctm=False，beats_representation_v1_best=False。候选角色=no_gain。

## 10. Ablation
ablation_summary.csv 记录了每个 test-evaluated SEC-QEC 配置相对 exact Final-D4 的 EER delta、alpha 与 union coverage。

## 11. Best candidate decision
best deploy candidate role=no_gain，status=not_candidate。recommend_promote_to_main_method=False。

## 12. Conclusion
SEC-QEC-CTM 是一个更像论文方法的安全约束 template-level 创新尝试。若本轮未形成 strong/ideal candidate，则说明在不改变 binary 的前提下，仅靠安全受限的 score/mask 层纠错仍难稳定超过 Final-D4；本方向应停止作为主线，后续若继续探索，应改换为 cluster-level 互补或 train-only confidence gate，而不是 SEC-QEC 简单 v2。
