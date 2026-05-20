# RawBinary-Backbone-TailImprove StageB-Refine Report

## 1. 目的

本阶段聚焦 fine-tuning stability repair，不是最终优化，不改 Final D4，不写旧目录。

## 2. Stage B 失败回顾

- R0 baseline 和 Stage A 一致
- Stage B 的 original / tail-aware fine-tune 一启动就出现 gate、D4、unknown、revocation 明显劣化

## 3. 方法

- low lr + beta fixed=1
- freeze BN
- freeze backbone / hash-only
- teacher preservation / cosine preservation / sign preservation
- 轻量 tail loss 仅作为附加诊断

## 4. Loader / No-train 检查

- Z0_load_extract_no_train: False
- loader_export_ok: False

## 5. Stability 结果

- R0_eval[baseline]: status=reference, gate=0.07816091954022988, frozenD4=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436, bit_flip=0.0, high_conf_flip020=0.0
- Z0_load_extract_no_train[no_train]: status=loader_mismatch, gate=0.08489326765188834, frozenD4=0.08735960591133007, unknown=4.926108374384236e-06, revocation=0.40732825875282286, bit_flip=0.04581298828125, high_conf_flip020=9.685605253472289e-05
- S1_original_lr1e6_beta1[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- S2_original_lr1e7_beta1[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- S3_freeze_bn_lr1e6[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- S4_freeze_backbone_hashonly[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- P1_preserve_only[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- P2_sign_preserve[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- P3_preserve_tail_light[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None
- P4_preserve_hardneg_light[last]: status=skipped, gate=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None, high_conf_flip020=None

## 6. Preservation 结果

- preserve_helped=False
- sign_preserve_helped=False

## 7. Light-tail 结果

- recommend_stageB_refine_tail=False

## 8. 最佳稳定候选

- stable_candidate_available=False
- strong_stable_candidate_available=False
- deploy_candidate_available=False
- best_candidate={'generated_utc': '2026-05-06T20:07:57.942251+00:00', 'stable_candidate_available': False, 'strong_stable_candidate_available': False, 'deploy_candidate_available': False, 'best_candidate': None}

## 9. 下一步建议

- recommend_stageC_full_training=False
- need_manual_loader_fix=True
- need_manual_training_fix=False

## 10. 结论

StageB-Refine 不成立。
