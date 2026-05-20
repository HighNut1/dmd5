# CTMTeacherDistill-v1 Report

## Purpose

Try to convert the `Joint v1 / J2_layer4_fixed_mask_epoch4` embedding-level proxy signal into a real image-level checkpoint.

## Main Result

- Best real-model CTM diagnostic: `D4_layer4_teacher_strong / step30`
- Final-D4 EER: `0.07205911330049262`
- Full1024 gate EER: `0.07881773399014778`
- Allpairs EER: `0.09209770114942528`
- Deploy candidate: `False`

## Best Guardrail-Friendly Points

- `D4_layer4_teacher_strong / step10`: Final-D4 `0.07254187192118228`, full1024 `0.07701149425287357`, allpairs `0.09173850574712644`, deploy `True` in the 50-seed scan.
- `D5_m2_teacher_guardrail / step12`: Final-D4 `0.07252545155993433`, full1024 `0.07816091954022988`, allpairs `0.09148706896551724`, deploy `True` in the 50-seed scan.

## Interpretation

Teacher distillation produced a real image-level improvement, but it did not approach the proxy upper bound `0.06543277914614123`, and it did not reach `<0.0700`.

The stronger settings reduce Final-D4 EER, but the same familiar failure appears: full1024 or allpairs geometry begins to degrade before the model crosses 7%.

