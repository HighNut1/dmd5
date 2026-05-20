# StageB-Refine-v2 Report

## 1. 目的

本阶段基于 LoaderAlign 找到的 aligned checkpoint，重新验证 fine-tune stability；不改 Final D4，不写旧目录。

## 2. Aligned Checkpoint

- checkpoint: /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth
- loader: kc_nct_improve_loader
- extractor: baseline_prebinary_export
- loader-align reproduced gate=0.07816091954022988, allpairs=0.0927801724137931, frozenD4=0.07289326765188835

## 3. Z0 门禁

- R0 reproduced: True
- Z0_aligned_no_train reproduced: True
- aligned loader ok: True

## 4. Original-loss 微调

- R0_eval[baseline]: status=reference, gate=0.07816091954022988, allpairs=0.0927801724137931, frozenD4=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436, bit_flip=0.0
- Z0_aligned_no_train[no_train]: status=aligned_gate_pass, gate=0.07816091954022988, allpairs=0.0927801724137931, frozenD4=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436, bit_flip=0.0
- S1_original_20b_lr1e7[last]: status=not_candidate, gate=0.08292282430213464, allpairs=0.09899425287356321, frozenD4=0.08574712643678162, unknown=0.0, revocation=0.40811947613954547, bit_flip=0.07928059895833334
- S2_original_50b_lr1e7[last]: status=not_candidate, gate=0.08522167487684729, allpairs=0.10035919540229885, frozenD4=0.0844006568144499, unknown=3.7766830870279144e-05, revocation=0.40723597794771194, bit_flip=0.0808349609375
- S3_original_50b_lr5e7[last]: status=skipped, gate=None, allpairs=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None
- S4_freeze_bn_50b[last]: status=not_candidate, gate=0.07750410509031198, allpairs=0.09357040229885058, frozenD4=0.07546633825944171, unknown=0.0, revocation=0.4092241472005844, bit_flip=0.01917724609375
- S5_freeze_backbone_50b[last]: status=not_candidate, gate=0.08571428571428572, allpairs=0.10035919540229885, frozenD4=0.08425615763546798, unknown=3.7766830870279144e-05, revocation=0.40718363732099533, bit_flip=0.0809326171875
- P1_preserve[last]: status=skipped, gate=None, allpairs=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None
- P2_preserve_cos[last]: status=skipped, gate=None, allpairs=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None
- P3_sign_preserve[last]: status=not_candidate, gate=0.08341543513957307, allpairs=0.10028735632183908, frozenD4=0.08414449917898194, unknown=4.9261083743842354e-05, revocation=0.40740221589803693, bit_flip=0.08048909505208333
- T1_tail_light[last]: status=skipped, gate=None, allpairs=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None
- T2_imp_light[last]: status=not_candidate, gate=0.08308702791461413, allpairs=0.10010775862068966, frozenD4=0.08414778325123154, unknown=4.9261083743842354e-05, revocation=0.4074068373441696, bit_flip=0.0804931640625
- T3_hardneg_light[last]: status=skipped, gate=None, allpairs=None, frozenD4=None, unknown=None, revocation=None, bit_flip=None

## 5. Preservation 结果

- preserve_helped=False
- sign_preserve_helped=False

## 6. Light-tail 结果

- light_tail_helped=False

## 7. Candidate

- stable_candidate_available=False
- tail_ready_candidate_available=False
- deploy_candidate_available=False
- best_candidate={'generated_utc': '2026-05-07T03:23:22.216130+00:00', 'aligned_checkpoint_path': '/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth', 'stable_candidate_available': False, 'tail_ready_candidate_available': False, 'deploy_candidate_available': False, 'best_group_name': None, 'best_checkpoint_tag': None, 'candidate_status': None, 'best_candidate': None}

## 8. 下一步建议

- recommend_stageB_refine_tail=False
- recommend_stageC_small_full_training=False
- recommend_back_to_loader_align=False
- need_training_stability_fix=True

## 9. 结论

当前仍应把重点放在门禁或稳定性修复上。
