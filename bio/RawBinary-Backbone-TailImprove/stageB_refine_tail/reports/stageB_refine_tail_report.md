# StageB-Refine-Tail Report

## 1. 目的

本阶段从 FreezeBN batch20 出发，做轻量 tail-aware 微调，目标是在不破坏 frozen D4 与高置信符号位的前提下继续压 gate、overlap 和 recomputed D4。

## 2. B20 初始化

- aligned checkpoint: /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth
- B20 init checkpoint: /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth
- B20 reproduced: True
- B20 reference row: {'group_name': 'B20_init_eval', 'checkpoint_tag': 'init', 'batch_idx': 20, 'init_checkpoint': '/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth', 'lr': None, 'beta_mode': 'fixed', 'freeze_bn': True, 'bn_eval_mode': True, 'bn_affine_trainable': False, 'num_trainable_params': None, 'loss_config': 'freezebn_batch20_reference', 'hard_negative_enabled': False, 'notes': 'stageB_freezebn_v3 Trace_S4_like batch20 no-train extraction', 'z0_reproduced': None, 'b20_reproduced': True, 'eval_failed': False, 'skipped': False, 'full1024_gate_eer': 0.07832512315270936, 'allpairs_eer': 0.09166666666666666, 'genuine_p95': 0.39067382812499996, 'impostor_p5': 0.3330078125, 'overlap_proxy': 0.057666015624999956, 'frozen_d4_stolen_eer': 0.07266338259441707, 'recomputed_d4_stolen_eer': 0.07430213464696223, 'unknown_key_eer': 0.0, 'revocation': 0.4091053411364555, 'z_cosine_mean_vs_R0': 0.9995810985565186, 'bit_flip_vs_R0': 0.009090169270833334, 'high_conf_bit_flip_010_vs_R0': 0.0, 'high_conf_bit_flip_020_vs_R0': 0.0, 'near_zero_ratio_010': 0.19394938151041666, 'abs_z_mean_ratio_vs_R0': 0.9835227232861228, 'z_std_ratio_vs_R0': 0.9835186760949729, 'd4_selected_bit_flip_vs_R0': 0.009049479166666667, 'd4_selected_high_conf_flip_vs_R0': 0.0, 'd4_selected_near_zero_ratio': 0.1874294704861111, 'selected_drift_interpretation': 'selected_quality_gap_degraded', 'd4_selected_quality_gap': 0.20499129271859606, 'candidate_status': 'strong_tail_candidate'}

## 3. Original continuation

- O1_b20_orig_5b[batch5]: gate=0.07898193760262726, allpairs=0.09303160919540229, overlap=0.056689453124999956, frozenD4=0.07293924466338259, recomputedD4=0.07411986863711001, bit_flip=0.009562174479166666, selected_flip=0.009537760416666667
- O2_b20_orig_10b[batch5]: gate=0.07898193760262726, allpairs=0.09303160919540229, overlap=0.056689453124999956, frozenD4=0.07293924466338259, recomputedD4=0.07411986863711001, bit_flip=0.009562174479166666, selected_flip=0.009537760416666667

## 4. Genuine / rank light tail

- T2_b20_rank_light[batch10]: gate=0.07816091954022988, allpairs=0.09285201149425287, overlap=0.056689453124999956, frozenD4=0.07296880131362889, recomputedD4=0.07410344827586207, bit_flip=0.010050455729166666, selected_flip=0.010015190972222223

## 5. Impostor floor light tail

- T5_b20_rank_imp005[batch10]: gate=0.07816091954022988, allpairs=0.09281609195402299, overlap=0.05576171874999991, frozenD4=0.07296880131362889, recomputedD4=0.07400656814449917, bit_flip=0.010017903645833333, selected_flip=0.009988064236111111

## 6. D4-selected preservation

- P1_b20_d4_preserve[batch5]: gate=0.07898193760262726, allpairs=0.09303160919540229, overlap=0.056689453124999956, frozenD4=0.07299671592775041, recomputedD4=0.0740607553366174, bit_flip=0.009549967447916667, selected_flip=0.009532335069444444
- P2_b20_tail_d4_preserve[batch5]: gate=0.07898193760262726, allpairs=0.09306752873563219, overlap=0.056689453124999956, frozenD4=0.073, recomputedD4=0.0738177339901478, bit_flip=0.009541829427083334, selected_flip=0.009516059027777777

## 7. D4 selected-bit drift

- B20_init_eval[init]: selected_flip=0.009049479166666667, selected_high_conf_flip=0.0, selected_near_zero=0.1874294704861111, quality_gap=0.20499129271859606, interpretation=selected_quality_gap_degraded
- O1_b20_orig_5b[batch5]: selected_flip=0.009537760416666667, selected_high_conf_flip=0.0, selected_near_zero=0.18751627604166668, quality_gap=0.20492707050492612, interpretation=selected_quality_gap_degraded
- O2_b20_orig_10b[batch5]: selected_flip=0.009537760416666667, selected_high_conf_flip=0.0, selected_near_zero=0.18751627604166668, quality_gap=0.20492707050492612, interpretation=selected_quality_gap_degraded
- T2_b20_rank_light[batch10]: selected_flip=0.010015190972222223, selected_high_conf_flip=0.0, selected_near_zero=0.18765733506944443, quality_gap=0.2048866209333949, interpretation=selected_quality_gap_degraded
- T5_b20_rank_imp005[batch10]: selected_flip=0.009988064236111111, selected_high_conf_flip=0.0, selected_near_zero=0.18765190972222223, quality_gap=0.20491114189928847, interpretation=selected_quality_gap_degraded
- P1_b20_d4_preserve[batch5]: selected_flip=0.009532335069444444, selected_high_conf_flip=0.0, selected_near_zero=0.18751085069444445, quality_gap=0.2049198010741653, interpretation=selected_quality_gap_degraded
- P2_b20_tail_d4_preserve[batch5]: selected_flip=0.009516059027777777, selected_high_conf_flip=0.0, selected_near_zero=0.18748372395833332, quality_gap=0.20493825527247536, interpretation=selected_quality_gap_degraded

## 8. Candidate

- safe_tail_candidate_available=True
- strong_tail_candidate_available=True
- deploy_candidate_available=False
- best_candidate={'generated_utc': '2026-05-07T05:27:58.790672+00:00', 'aligned_checkpoint_path': '/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth', 'init_checkpoint_path': '/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth', 'safe_tail_candidate_available': True, 'strong_tail_candidate_available': True, 'deploy_candidate_available': False, 'best_group_name': 'B20_init_eval', 'best_checkpoint_tag': 'init', 'best_batch_idx': 20, 'candidate_status': 'strong_tail_candidate', 'best_candidate': {'group_name': 'B20_init_eval', 'checkpoint_tag': 'init', 'batch_idx': 20, 'init_checkpoint': '/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth', 'lr': None, 'beta_mode': 'fixed', 'freeze_bn': True, 'bn_eval_mode': True, 'bn_affine_trainable': False, 'num_trainable_params': None, 'loss_config': 'freezebn_batch20_reference', 'hard_negative_enabled': False, 'notes': 'stageB_freezebn_v3 Trace_S4_like batch20 no-train extraction', 'z0_reproduced': None, 'b20_reproduced': True, 'eval_failed': False, 'skipped': False, 'full1024_gate_eer': 0.07832512315270936, 'allpairs_eer': 0.09166666666666666, 'genuine_p95': 0.39067382812499996, 'impostor_p5': 0.3330078125, 'overlap_proxy': 0.057666015624999956, 'frozen_d4_stolen_eer': 0.07266338259441707, 'recomputed_d4_stolen_eer': 0.07430213464696223, 'unknown_key_eer': 0.0, 'revocation': 0.4091053411364555, 'z_cosine_mean_vs_R0': 0.9995810985565186, 'bit_flip_vs_R0': 0.009090169270833334, 'high_conf_bit_flip_010_vs_R0': 0.0, 'high_conf_bit_flip_020_vs_R0': 0.0, 'near_zero_ratio_010': 0.19394938151041666, 'abs_z_mean_ratio_vs_R0': 0.9835227232861228, 'z_std_ratio_vs_R0': 0.9835186760949729, 'd4_selected_bit_flip_vs_R0': 0.009049479166666667, 'd4_selected_high_conf_flip_vs_R0': 0.0, 'd4_selected_near_zero_ratio': 0.1874294704861111, 'selected_drift_interpretation': 'selected_quality_gap_degraded', 'd4_selected_quality_gap': 0.20499129271859606, 'candidate_status': 'strong_tail_candidate'}}

## 9. 下一步建议

- recommend_stageB_refine_tail_v2=True
- recommend_stageC_small_full_training=False
- recommend_stop_tail_refine=False
- need_more_stability_fix=False

## 10. 结论

tail refine did not reach deploy level; decisions should be based on whether any light-tail group beat B20 without harming D4.
