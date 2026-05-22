# OFGG2FusionThresholdDistill-v2 Phase1A-Confirm-A1 Report

> Phase1A-Confirm-A1 is a frozen single-config confirmatory diagnostic after Phase1A exploratory final-reference results. Because final reference results have already been observed, any formal deploy claim still requires a later frozen single-candidate confirmatory protocol or fresh held-out protocol.

## Frozen Registry
- frozen config: `A1_l4h_s4_lr5e8_k128_h01_p8`, layer4_head, steps=4, lr=5e-8, hard_k=128, lambda_hard=0.1, lambda_preserve=8.0
- repeat seeds: `20260521, 20260522, 20260523`
- registry timestamp < training start: `True`
- no candidates added after training: `True`

## Resource Hash / Determinism
- H1 checkpoint hash: `adaeec78e4d26802cd5907448dd0b2f97bf79ba96c4400eb0a625769aad5119a`
- teacher score cache hash: `2a4eb21d4223841873f75c55a4d26c99df0ebe763a53ba5ca636ba97ae2c693c`
- hard pair manifest hash: `7194a8ee10f925f154692208f3051adb59ba7696ab7a2f0ef50cc0817bdb0d1e`
- selected dims/profile hash: `no_binarization_config=6d283c8abf58dcc347727a9bc6526c92397122c44ac6458018cf6873b19ddd37; final_d4_config=ba532659f1894683ad1011da977682e679e1364d814c894c3112259046698be9; profile_cache=89fd22eb67671d8dcdafabe7a350b06fc9c6dfe85c230411ddfb88132685bcc7`
- deterministic flags: `[{'seed': 20260521, 'pythonhashseed': '20260521', 'random_seed_set': True, 'numpy_seed_set': True, 'torch_manual_seed_set': True, 'torch_cuda_manual_seed_all_set': True, 'torch_deterministic_algorithms_enabled': True, 'torch_deterministic_algorithms_requested_warn_only': True, 'torch_deterministic_algorithms_error': '', 'cudnn_deterministic': True, 'cudnn_benchmark': False}]`
- nondeterminism risks: `['CUDA kernels may still have nondeterministic implementations despite deterministic flags.', 'Phase1A original A1 was produced before this explicit resource hash audit, so exact mismatch requires seed-row/config/hash diagnosis.']`

## Confirm Training Summary
| repeat | seed | steps | lr | final_loss | grad_ok | selected_bit_flip_proxy | checkpoint_path | status |
|---|---:|---:|---:|---:|---|---:|---|---|
| A1_confirm_seed20260521 | 20260521 | 4 | 5e-08 | 0.7910003066062927 | True | 2.0667990611400455e-05 | /root/autodl-tmp/cui/bio/newtry/OFGG2FusionThresholdDistill-v2/checkpoints/phase1a_confirm_a1/A1_confirm_seed20260521/A1_confirm_seed20260521_last.pth | trained |
| A1_confirm_seed20260522 | 20260522 | 4 | 5e-08 | 0.6759632229804993 | True | 0.0 | /root/autodl-tmp/cui/bio/newtry/OFGG2FusionThresholdDistill-v2/checkpoints/phase1a_confirm_a1/A1_confirm_seed20260522/A1_confirm_seed20260522_last.pth | trained |
| A1_confirm_seed20260523 | 20260523 | 4 | 5e-08 | 0.6668592691421509 | True | 6.200397183420137e-05 | /root/autodl-tmp/cui/bio/newtry/OFGG2FusionThresholdDistill-v2/checkpoints/phase1a_confirm_a1/A1_confirm_seed20260523/A1_confirm_seed20260523_last.pth | trained |

## Confirm Evaluation Summary
| repeat | Final-D4 EER | delta_vs_H1 | delta_vs_Phase1A_A1 | full1024 | allpairs | unknown | revocation | deploy | selected_flip | new_FA | corrected_FA | new_FR | corrected_FR |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A1_confirm_seed20260521 | 0.072376026272578 | -4.761904761903246e-05 | -2.7421995230092477e-11 | 0.07799671592775041 | 0.09181034482758621 | 0.0 | 0.4094730168581009 | True | 0.00011935763888888888 | 0 | 1 | 0 | 0 |
| A1_confirm_seed20260522 | 0.07241215106732349 | -1.1494252873542332e-05 | 3.61247673234949e-05 | 0.07832512315270936 | 0.09181034482758621 | 9.852216748768473e-06 | 0.40975511878728865 | False | 0.00014105902777777776 | 0 | 1 | 0 | 0 |
| A1_confirm_seed20260523 | 0.07247619047619047 | 5.254515599344145e-05 | 0.00010016417619047868 | 0.07799671592775041 | 0.09173850574712644 | 3.284072249589491e-06 | 0.4092878943681717 | True | 0.000146484375 | 0 | 1 | 0 | 0 |

## Reproducibility Audit
- seed20260521 expected Final-D4: `0.0723760263`
- seed20260521 actual Final-D4: `0.072376026272578`
- diff: `2.7421995230092477e-11`
- exact_reproducibility_pass: `True`
- diagnosis: `{'dataloader_order_possible': False, 'cudnn_nondeterminism_possible': False, 'hard_pair_manifest_hash_recorded': True, 'config_hash_recorded': True, 'evaluator_seed_rows_match': True, 'notes': []}`

## Stability Repeat Summary
- mean/std Final-D4: `0.07242145593869732` / `4.1417809332000655e-05`
- num_repeats_beating_H1: `2`
- num_repeats_deploy_true: `2`
- num_repeats_paired_delta_pass: `0`
- num_repeats_error_transition_pass: `3`
- stability_pass: `True`

## Paired / Error / Score Evidence
- paired_delta_pass: `False`
- aggregate bootstrap CI: `{'ci_low': -7.389162561576355e-05, 'ci_median': -3.2840722495886685e-06, 'ci_high': 7.881773399014807e-05, 'available': True, 'not_obviously_right_biased': True}`
- error_transition_pass: `True`
- score_distribution_pass: `False`
- interpretation: `['no repeat passes paired_delta', 'no meaningful score distribution improvement', 'improvement only appears as threshold interpolation / one-pair movement']`

## Fresh Protocol Feasibility
- fresh held-out protocol found: `False`
- usable without leakage: `False`
- recommendation: `A formal deploy claim needs new data or a newly frozen confirmatory protocol before viewing final-reference results.`

## Decision
- confirm_success: `False`
- distill_stop_recommendation: `True`
- recommended_next_direction: `Do not run Phase1B. The H1-start threshold-aware distillation line appears to be at absorption limit. Next recommended direction: System-B protected score-level matcher or a genuinely new template architecture.`
- decision_option: `C`

## Safety
- old directories modified: `False`
- H1 checkpoint modified: `False`
- final test used for training: `False`
- final test used for config selection: `False`
- checkpoints saved only under v2: `True`
