# BQCT-Guided Margin Retrain v3 Report

## 1. 目的

V3 是 V2_B deploy candidate 的稳定性确认，不是继续大规模调参。本阶段只围绕 V2_B 的 margin + decorrelation loss family 做 dense checkpoint 复现、多 seed 稳定性、小范围局部微扫和 score-level/bootstrap 审计。

## 2. V2 结果回顾

V2_B / batch8 指标：gate=0.07816091954022988, allpairs=0.09166666666666666, overlap=0.056689453124999956, CTM EER=0.07279967159277505, unknown=0.0, revocation=0.4090340620279312, bit_flip=0.00016276041666666666。提升幅度很小，因此 V3 重点验证它是否稳定、可复现，而不是继续扩大训练。

## 3. V3 实验设置

V3 包含 exact replication、多 seed、batch6-12 dense checkpoint、local micro-sweep，以及 score-level / bootstrap audit。

- V3_R_exact_replication_seed20260508: seed=20260508, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_R_exact_replication_seed20260509: seed=20260509, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_R_exact_replication_seed20260510: seed=20260510, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_S1_exact: seed=20260508, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_S2_lower_lr: seed=20260508, lr=1e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_S3_higher_lr: seed=20260508, lr=3e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=5e-05, max_batches=12
- V3_S4_weaker_margin: seed=20260508, lr=2e-08, margin=0.1, lambda_margin=0.0005, lambda_decorr=5e-05, max_batches=12
- V3_S5_weaker_decorr: seed=20260508, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=2e-05, max_batches=12
- V3_S6_stronger_decorr: seed=20260508, lr=2e-08, margin=0.1, lambda_margin=0.001, lambda_decorr=8e-05, max_batches=12

## 4. R0 / Z0 门禁

- R0 reproduced: True
- Z0 reproduced: True
- R0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, overlap=0.056689453124999956, frozen_ctm=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436
- Z0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, frozen_ctm=0.07289326765188835, bit_flip=0.0, z_cosine=1.0

## 5. Multi-seed replication

- V3_R_exact_replication_seed20260508: seed=20260508, best=batch6, deploy=True, stable_window=6,7,8,9,10, ctm=0.07281609195402299, gate=0.07816091954022988, allpairs=0.09170258620689656, overlap=0.056689453124999956, bit_flip=0.00017496744791666667
- V3_R_exact_replication_seed20260509: seed=20260509, best=batch12, deploy=False, stable_window=6,7,8,9,10, ctm=0.07277011494252873, gate=0.07832512315270936, allpairs=0.09166666666666666, overlap=0.057666015624999956, bit_flip=0.00021158854166666667
- V3_R_exact_replication_seed20260510: seed=20260510, best=batch12, deploy=True, stable_window=6,7,9,10, ctm=0.07283251231527092, gate=0.07816091954022988, allpairs=0.09163074712643678, overlap=0.056689453124999956, bit_flip=0.00020751953125

结论：2/3 seeds 是否复现 deploy 或 near-deploy = True；batch8 附近是否存在稳定窗口 = True。

## 6. Local micro-sweep

- V3_S1_exact: lr=2e-08, lambda_margin=0.001, lambda_decorr=5e-05, best=batch6, role=deploy_margin_candidate, deploy=True, ctm=0.07281609195402299, gate=0.07816091954022988, allpairs=0.09170258620689656, overlap=0.056689453124999956
- V3_S2_lower_lr: lr=1e-08, lambda_margin=0.001, lambda_decorr=5e-05, best=batch8, role=deploy_margin_candidate, deploy=True, ctm=0.07283908045977011, gate=0.07816091954022988, allpairs=0.09181034482758621, overlap=0.056689453124999956
- V3_S3_higher_lr: lr=3e-08, lambda_margin=0.001, lambda_decorr=5e-05, best=batch10, role=deploy_margin_candidate, deploy=True, ctm=0.07279310344827586, gate=0.07816091954022988, allpairs=0.09173850574712644, overlap=0.056689453124999956
- V3_S4_weaker_margin: lr=2e-08, lambda_margin=0.0005, lambda_decorr=5e-05, best=batch6, role=deploy_margin_candidate, deploy=True, ctm=0.07280131362889984, gate=0.07816091954022988, allpairs=0.09177442528735633, overlap=0.056689453124999956
- V3_S5_weaker_decorr: lr=2e-08, lambda_margin=0.001, lambda_decorr=2e-05, best=batch6, role=deploy_margin_candidate, deploy=True, ctm=0.07279967159277505, gate=0.07816091954022988, allpairs=0.09173850574712644, overlap=0.056689453124999956
- V3_S6_stronger_decorr: lr=2e-08, lambda_margin=0.001, lambda_decorr=8e-05, best=batch6, role=deploy_margin_candidate, deploy=True, ctm=0.07285550082101805, gate=0.07816091954022988, allpairs=0.09170258620689656, overlap=0.056689453124999956

结论：local micro-sweep 用来判断 lr=2e-8、lower/higher lr、weaker margin、weaker/stronger decorrelation 是否出现更稳定点。最终 best=V3_R_exact_replication_seed20260510 / batch12 / seed=20260510。

## 7. Score-level / Bootstrap audit

- score_level_audit_available: True，rows=6
- bootstrap_available: True
- bootstrap_improvement_stable_against_R0: False

如果 bootstrap 不支持稳定提升，则说明 CTM EER 的小幅下降还不足以作为独立统计证据；如果支持，则说明 V3 best 相对 R0 的 CTM seed-level 差值在本轮 bootstrap 中稳定为负。

## 8. Candidate selection

- best candidate: V3_R_exact_replication_seed20260510 / batch12 / seed=20260510
- best role: stable_deploy_margin_candidate
- stable_deploy_margin_candidate: True
- deploy_margin_candidate: True
- safe_margin_quality_improvement: False
- security_failure_observed: False
- stability_failure_observed: False

## 9. 是否需要 V4

如果 V3 稳定 deploy，则不默认继续 V4，建议进入结果固化和论文整合；如果只是偶然小点，则停止 margin retrain；只有 local micro-sweep 发现明确、可重复的新方向，才建议极小 V4。本轮 recommend_margin_retrain_v4=False。

## 10. 结论

R0 门禁通过，Z0 无训练导出门禁通过。V2_B exact 配方在 V3 中得到复现。多 seed 稳定性成立，本轮有效 seed 数为 3。batch6-10 附近存在稳定窗口。score-level audit 可用，bootstrap 没有证明稳定优于 R0。best candidate 为 V3_R_exact_replication_seed20260510 / batch12 / seed=20260510，角色为 stable_deploy_margin_candidate。安全门禁方面没有观察到 unknown/revocation 失败。稳定性方面没有观察到超阈值 bit flip 风险。V4 不作为默认下一步。论文最终结果建议并入，作为 BQ-CT-guided margin refinement 稳定性证据。

skipped / failed items:
- none
