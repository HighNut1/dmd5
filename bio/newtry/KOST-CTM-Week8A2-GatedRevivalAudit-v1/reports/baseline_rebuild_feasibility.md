# Baseline Rebuild Feasibility

## A. A2-as-trainable-baseline
- feasible: true
- route status: main_trainable_baseline
- gap vs P1 diagnostic EER: 0.206987
- fastest path: true

## B. Rebuild-strong-global-baseline
- feasible: true
- DB2 remains forbidden
- expected time: longer than A2 path

- recommended baseline: A2_local_guided_global_epoch1.5.pth as fastest non-P1-equivalent trainable start; rebuild strong global baseline as fallback
