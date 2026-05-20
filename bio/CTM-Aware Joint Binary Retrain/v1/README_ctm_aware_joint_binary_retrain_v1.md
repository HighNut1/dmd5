# CTM-Aware Joint Binary Retrain v1

本目录实现 `CTM-Aware Joint Binary Retrain v1`。它不是 BinaryHead-v4，也不是局部 guardrail repair，而是把 binary representation、CTM selected bits、weighted Hamming hard-tail loss、dynamic mask update、security/stability guardrail 放入同一条训练和评估闭环。

运行方式：

```bash
cd "/root/autodl-tmp/cui/bio/CTM-Aware Joint Binary Retrain/v1"
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_joint_binary_retrain_v1.py
```

## 输入资源

唯一允许的模型初始化 checkpoint 是 aligned checkpoint：

`/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`

本目录只读 baseline embeddings、BinaryHead-v1/v2/v3、CTM-aware retrain v3、Final-D4、BQ-CT、Pareto 和 StageA 资源。所有新增输出都只写入本目录。

## 输出解读

- `results/model_scope_audit.json`: checkpoint 中 layer4/last feature block、hash head、classifier 的定位结果，以及本版是否使用 lightweight joint proxy。
- `results/z0_reproduction_report.json`: R0/Z0 复现门禁。
- `results/ctm_mask_audit.csv`: Final-D4 fixed mask 的 selected bits/weights 审计。
- `results/bit_quality_cycle*.csv`: 每个 mask cycle 的 per-bit quality。
- `results/mask_update_history.csv`: alternating mask 的 overlap、selected quality 和 weighted gap 演化。
- `results/joint_retrain_v1_summary.csv`: J1-J4 checkpoint 的 BQ-CT/security/stability/mask 总表。
- `results/best_joint_retrain_candidate.json`: 综合规则选出的 best candidate。
- `results/joint_retrain_v1_decision_report.json`: 机器可读决策。
- `reports/ctm_aware_joint_binary_retrain_v1_report.md`: 人读报告，回答 head-only、layer4、alternating mask、key security 与是否继续 joint retrain v2。
