# Stage2-Refine Report

## 1. 目的

本阶段围绕 Stage 2 的 C2 强 recomputed D4 信号继续做保守化 refine，重点检查 residual strength、chaos dynamics、preservation、far-sign consistency 与 hard negative sampling 是否能修复 unknown guardrail 和 raw full1024 tail 问题。

## 2. 数据与基线复现

- train/test embedding 已读取；R0 full1024 reproduced = `true`。
- Final D4 large_100 stolen-key reproduced = `true`。
- R0 gate full1024 EER = `0.078161`，R0 all-pairs full1024 EER = `0.092780`，R0 overlap_proxy = `0.056689`。
- R0 frozen D4 abs_z stolen-key EER = `0.072893`。
- Stage 2 C2 参考: recomputed D4 = `0.069599`，frozen abs_q = `0.073443`，max unknown = `0.002406`。

## 3. 方法

- C2_base_repro。
- rho reduction。
- alpha reduction。
- stronger preservation。
- far-sign consistency。
- hard negative sampling。

## 4. Full1024 / Tail 结果

- C2_base_repro: all_pairs=0.095402, genuine_p95=0.383789, impostor_p5=0.323242, overlap_proxy=0.060547.
- C2_rho005: all_pairs=0.095833, genuine_p95=0.388672, impostor_p5=0.325146, overlap_proxy=0.063525.
- C2_rho002: all_pairs=0.095797, genuine_p95=0.391602, impostor_p5=0.333008, overlap_proxy=0.058594.
- C2_alpha01: all_pairs=0.096947, genuine_p95=0.392578, impostor_p5=0.329102, overlap_proxy=0.063477.
- C1_alpha01: all_pairs=0.095869, genuine_p95=0.390625, impostor_p5=0.330078, overlap_proxy=0.060547.
- C2_preserve03: all_pairs=0.096839, genuine_p95=0.392627, impostor_p5=0.330078, overlap_proxy=0.062549.
- C2_hardneg: all_pairs=0.096049, genuine_p95=0.400439, impostor_p5=0.339844, overlap_proxy=0.060596.

## 5. Frozen D4 / Recomputed D4 结果

- C2_base_repro: frozen abs_q=0.075276, recomputed=0.075407, max_unknown=0.001479.
- C2_rho005: frozen abs_q=0.077974, recomputed=0.077677, max_unknown=0.001018.
- C2_rho002: frozen abs_q=0.079020, recomputed=0.081020, max_unknown=0.000105.
- C2_alpha01: frozen abs_q=0.077018, recomputed=0.075910, max_unknown=0.000893.
- C1_alpha01: frozen abs_q=0.076294, recomputed=0.075445, max_unknown=0.001250.
- C2_preserve03: frozen abs_q=0.076506, recomputed=0.077304, max_unknown=0.000094.
- C2_hardneg: frozen abs_q=0.081113, recomputed=0.077427, max_unknown=0.000470.

## 6. Unknown Guardrail

- C2_base_repro: max_unknown=0.001479, guardrail_passed=false, candidate_status=ok.
- C2_rho005: max_unknown=0.001018, guardrail_passed=false, candidate_status=ok.
- C2_rho002: max_unknown=0.000105, guardrail_passed=true, candidate_status=ok.
- C2_alpha01: max_unknown=0.000893, guardrail_passed=true, candidate_status=ok.
- C1_alpha01: max_unknown=0.001250, guardrail_passed=false, candidate_status=ok.
- C2_preserve03: max_unknown=0.000094, guardrail_passed=true, candidate_status=ok.
- C2_hardneg: max_unknown=0.000470, guardrail_passed=true, candidate_status=ok.
- 即使 recomputed D4 很强，只要 unknown 超过 guardrail，也不能当作最终候选。

## 7. Logit Shift 与 Far-bit Flip

- C2_base_repro: shift_abs_mean=0.104909, far_flip=0.008426, near_flip=0.226568, bit_flip=0.089103.
- C2_rho005: shift_abs_mean=0.081501, far_flip=0.003112, near_flip=0.191141, bit_flip=0.072652.
- C2_rho002: shift_abs_mean=0.041229, far_flip=0.000155, near_flip=0.105995, bit_flip=0.039299.
- C2_alpha01: shift_abs_mean=0.068536, far_flip=0.001317, near_flip=0.162601, bit_flip=0.060966.
- C1_alpha01: shift_abs_mean=0.065126, far_flip=0.001156, near_flip=0.154460, bit_flip=0.057853.
- C2_preserve03: shift_abs_mean=0.051904, far_flip=0.000129, near_flip=0.131190, bit_flip=0.048600.
- C2_hardneg: shift_abs_mean=0.060266, far_flip=0.002706, near_flip=0.161479, bit_flip=0.061426.

## 8. Hard Negative 效果

- C2_hardneg: impostor_p5=0.339844, overlap_proxy=0.060596, max_unknown=0.000470.

## 9. 最佳候选

- 没有候选。原因: no candidate satisfied either deployable or diagnostic criteria.

## 10. 下一步建议

- Stage2-Refine 已先完成 R0 full1024 与 frozen D4 门禁复现，因此本轮 conservative chaos head 结果具备可比性。 C2_base_repro 没有完全贴近 Stage 2 的 C2，但仍能提供有价值的对照。 降低 rho 对 unknown 恢复或结构保守化有帮助，降低 alpha 显示出一定帮助。 preserve 与 far-sign consistency 对 far-bit flip 约束更有效，hard negative 对 impostor low-tail 有一定帮助。 从 full1024 all-pairs 与 overlap_proxy 看，当前 refine 路线仍未超过 R0 基线。 从 frozen D4 与 recomputed D4 看，当前方法没有稳定保住 Stage 2 C2 的优势。 unknown-key 与 revocation guardrail 至少有部分组恢复到可接受区间。 综合来看，更适合转向 RawBinary-Backbone-TailImprove。

## 11. 结论

- Stage2-Refine 没有形成满足要求的候选。
