# StageB-FreezeBN-v3 Report

## 1. 目的

本阶段围绕 freeze BN 细化训练稳定性，目标是在 aligned checkpoint 基础上把 frozen D4 从 S4 参考值继续压低。

## 2. 背景

- aligned checkpoint: /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth
- StageB-Refine-v2 S4_freeze_bn_50b: gate=0.07750410509031198, allpairs=0.09357040229885058, frozenD4=0.07546633825944171, bit_flip=0.01917724609375

## 3. R0 / Z0 门禁

- R0 reproduced: True
- Z0_aligned_no_train reproduced: True

## 4. Trace_S4_like 中间 checkpoint

- batch10: gate=0.08095238095238096, frozenD4=0.07257307060755337, bit_flip=0.0048258463541666664, unknown=0.0, revocation=0.40903511494398115
- batch20: gate=0.07832512315270936, frozenD4=0.07266338259441707, bit_flip=0.009090169270833334, unknown=0.0, revocation=0.4091053411364555
- batch30: gate=0.07569786535303777, frozenD4=0.07304926108374384, bit_flip=0.012630208333333334, unknown=0.0, revocation=0.4090720704197884
- batch40: gate=0.07684729064039408, frozenD4=0.07424302134646962, bit_flip=0.015616861979166667, unknown=0.0, revocation=0.4091369903087616
- batch5: gate=0.07898193760262726, frozenD4=0.07320197044334976, bit_flip=0.002880859375, unknown=0.0, revocation=0.4090007627010345
- batch50: gate=0.07750410509031198, frozenD4=0.07549261083743843, bit_flip=0.019156901041666667, unknown=0.0, revocation=0.4092231824994087
- last: gate=0.07750410509031198, frozenD4=0.07549261083743843, bit_flip=0.019156901041666667, unknown=0.0, revocation=0.4092231824994087

## 5. Lower-lr FreezeBN 结果

- F2_freezebn_20b_lr1e7[batch10]: gate=0.07980295566502463, allpairs=0.09141522988505747, frozenD4=0.0727224958949097, bit_flip=0.0010294596354166667
- F2_freezebn_20b_lr1e7[batch20]: gate=0.08078817733990148, allpairs=0.09270833333333334, frozenD4=0.07264367816091954, bit_flip=0.00186767578125
- F2_freezebn_20b_lr1e7[last]: gate=0.08078817733990148, allpairs=0.09270833333333334, frozenD4=0.07264367816091954, bit_flip=0.00186767578125
- F3_freezebn_50b_lr1e7[batch20]: gate=0.08078817733990148, allpairs=0.09270833333333334, frozenD4=0.07264367816091954, bit_flip=0.00186767578125
- F3_freezebn_50b_lr1e7[batch50]: gate=0.0812807881773399, allpairs=0.09306752873563219, frozenD4=0.07236288998357963, bit_flip=0.0038818359375
- F3_freezebn_50b_lr1e7[last]: gate=0.0812807881773399, allpairs=0.09306752873563219, frozenD4=0.07236288998357963, bit_flip=0.0038818359375
- F5_freezebn_50b_lr5e8[batch20]: gate=0.07980295566502463, allpairs=0.09155890804597701, frozenD4=0.0727241379310345, bit_flip=0.0009318033854166667
- F5_freezebn_50b_lr5e8[batch50]: gate=0.07980295566502463, allpairs=0.09166666666666666, frozenD4=0.0725353037766831, bit_flip=0.0019816080729166668
- F5_freezebn_50b_lr5e8[last]: gate=0.07980295566502463, allpairs=0.09166666666666666, frozenD4=0.0725353037766831, bit_flip=0.0019816080729166668
- F1_freezebn_10b_lr1e7[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None
- F4_freezebn_20b_lr5e8[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None
- F6_freezebn_100b_lr1e7[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None

## 6. FreezeBN + Preservation 结果

- P3_freezebn_sign_preserve[batch20]: gate=0.08078817733990148, allpairs=0.09191810344827586, frozenD4=0.07263546798029558, bit_flip=0.00184326171875
- P3_freezebn_sign_preserve[batch50]: gate=0.0812807881773399, allpairs=0.09303160919540229, frozenD4=0.07235303776683087, bit_flip=0.003788248697916667
- P3_freezebn_sign_preserve[last]: gate=0.0812807881773399, allpairs=0.09303160919540229, frozenD4=0.07235303776683087, bit_flip=0.003788248697916667
- P5_freezebn_all_preserve[batch20]: gate=0.08045977011494253, allpairs=0.09188218390804598, frozenD4=0.07264203612479475, bit_flip=0.0018269856770833333
- P5_freezebn_all_preserve[batch50]: gate=0.0812807881773399, allpairs=0.09303160919540229, frozenD4=0.0723415435139573, bit_flip=0.0037760416666666667
- P5_freezebn_all_preserve[last]: gate=0.0812807881773399, allpairs=0.09303160919540229, frozenD4=0.0723415435139573, bit_flip=0.0037760416666666667
- P1_freezebn_preserve[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None
- P2_freezebn_preserve_cos[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None
- P4_freezebn_scale_preserve[last]: gate=None, allpairs=None, frozenD4=None, bit_flip=None

## 7. Candidate

- stable_candidate_available=True
- tail_ready_candidate_available=True
- deploy_candidate_available=False
- best_candidate={'generated_utc': '2026-05-07T04:16:19.669187+00:00', 'aligned_checkpoint_path': '/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth', 'stable_candidate_available': True, 'tail_ready_candidate_available': True, 'deploy_candidate_available': False, 'best_group_name': 'Trace_S4_like', 'best_checkpoint_tag': 'batch20', 'best_batch_idx': 20, 'candidate_status': 'tail_ready_candidate', 'best_candidate': {'group_name': 'Trace_S4_like', 'checkpoint_tag': 'batch20', 'batch_idx': 20, 'lr': 5e-07, 'beta_mode': 'fixed', 'freeze_bn': True, 'bn_eval_mode': True, 'bn_affine_trainable': False, 'bn_module_count': 36, 'num_trainable_params': 21895460, 'trainable_module_names_sample': ['backbone', 'hash_layer', 'classifier'], 'loss_config': 'freeze_bn_original_trace', 'notes': 'freeze-BN refinement run; prebinary export only', 'z0_reproduced': None, 'eval_failed': False, 'skipped': False, 'full1024_gate_eer': 0.07832512315270936, 'allpairs_eer': 0.09166666666666666, 'genuine_p95': 0.39067382812499996, 'impostor_p5': 0.3330078125, 'overlap_proxy': 0.057666015624999956, 'frozen_d4_stolen_eer': 0.07266338259441707, 'recomputed_d4_stolen_eer': 0.07430213464696223, 'unknown_key_eer': 0.0, 'revocation': 0.4091053411364555, 'z_cosine_mean_vs_R0': 0.9995810985565186, 'bit_flip_vs_R0': 0.009090169270833334, 'high_conf_bit_flip_010_vs_R0': 0.0, 'high_conf_bit_flip_020_vs_R0': 0.0, 'near_zero_ratio_010': 0.19394938151041666, 'abs_z_mean_ratio_vs_R0': 0.9835227232861228, 'z_std_ratio_vs_R0': 0.9835186760949729, 'delta_gate_vs_R0': 0.00016420361247947157, 'delta_d4_vs_FinalD4': -0.00022988505747127685, 'delta_d4_vs_S4_ref': -0.0028029556650246423, 'candidate_status': 'tail_ready_candidate'}}

## 8. 下一步建议

- recommend_stageB_refine_tail=True
- recommend_stageC_small_full_training=False
- need_more_freezebn_stability_fix=False
- recommend_stop_training=False

## 9. 结论

freeze BN refinement produced a usable next-step candidate.
