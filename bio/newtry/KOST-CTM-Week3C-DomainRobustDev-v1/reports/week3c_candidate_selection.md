# Week3C Candidate Selection

Selection used only DB1 calibration/validation development results. DB1 final and DB2 were not used.

| candidate | dev_eer | dev_far | dev_frr | dev_balanced | stable |
| --- | --- | --- | --- | --- | --- |
| C4_active_overlap_dynamic_zNorm_T11 | 0.1088464696223317 | 0.01291307471264368 | 0.43333333333333335 | 0.22312320402298852 | True |
| C3_soft30_ternary70_zNorm_T11 | 0.10880157019704434 | 0.013523706896551725 | 0.43333333333333335 | 0.22342852011494255 | True |
| C2_soft50_ternary50_zNorm_T11 | 0.10833333333333334 | 0.013451867816091954 | 0.43452380952380953 | 0.22398783866995076 | True |
| C6_dynamic_qualityNorm_T11 | 0.10942246510673234 | 0.01329022988505747 | 0.4357142857142857 | 0.2245022577996716 | True |
| C0_original_KOST_KG_zNorm_T11 | 0.11011519909688014 | 0.013649425287356323 | 0.4363095238095238 | 0.22497947454844008 | True |
| C5_original_qualityNorm_T11 | 0.1101241789819376 | 0.013559626436781609 | 0.4380952380952381 | 0.22582743226600988 | True |
| C7_original_activeBin_T11 | 0.11011519909688014 | 0.012948994252873564 | 0.44047619047619047 | 0.226712592364532 | True |
| C1_soft_only_zNorm_T11 | 0.1107181342364532 | 0.01305675287356322 | 0.44166666666666665 | 0.22736170977011494 | True |
| C8_soft50_activeBin_T11 | 0.10833333333333334 | 0.01271551724137931 | 0.44285714285714284 | 0.22778633004926108 | True |

Selected candidate: `C4_active_overlap_dynamic_zNorm_T11`

Ready to freeze for DB2: `false`

Reason: best candidate did not beat C0 by the pre-registered dev margin; dev FAR/FRR guardrail not satisfied
