# OFGG2FusionThresholdDistill-v2 Phase0B Report

## Student Score Probe
- calibration pairs: `236880`
- validation pairs: `236880`
- teacher score direction: `lower_score_more_genuine`
- student score direction: `lower_score_more_genuine`
- Pearson/Spearman: `0.9852443862635603` / `0.9776125878587254`
- final_test_used: `False`

## Hard Pair Mining
- k64 genuine/impostor: `192` / `217`
- k128 genuine/impostor: `397` / `417`
- k256 genuine/impostor: `791` / `815`
- hard_pair_mining_pass: `True`
- final_test_used: `False`

## Loss Activation
- loss_reg: `0.6398515105247498`
- loss_boundary_threshold: `0.6372733116149902`
- loss_boundary_percentile: `0.4335898160934448`
- loss_hard: `1.0734412670135498`
- loss_preserve: `7.019309133937668e-09`
- total_loss: `0.9616261124610901`
- grad_norm_head: `2.71930241316499`
- grad_norm_layer4: `9.393961486669237`
- loss_activation_pass: `True`
- final_test_used: `False`
