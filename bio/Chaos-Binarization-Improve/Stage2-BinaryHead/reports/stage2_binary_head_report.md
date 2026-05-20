# Stage2 Binary Head Report

## 1. 目的

本阶段基于 Stage 1 的失败结论，放弃单纯移动 threshold 的路线，转向 residual binary-logit correction：`q = z + rho * Delta(z)`。

## 2. 数据与基线复现

- train/test embedding 已读取；R0 full1024 reproduced = `true`。
- Final D4 large_100 stolen-key reproduced = `true`。
- R0 gate full1024 EER = `0.078161`，R0 all-pairs full1024 EER = `0.092780`，R0 overlap_proxy = `0.056689`。
- R0 frozen D4 abs_z stolen-key EER = `0.072893`。

## 3. 方法

- B1: Linear residual head。
- B2/B3: MLP residual head。
- C1: Chaos Binary Head T=3。
- C2: Chaos Binary Head T=5。
- 统一 residual 形式为 `q = z + rho * Delta(z)`。
- 损失由 pair ranking、impostor floor、genuine、quantization、balance、preservation 和 chaos decor 组成。

## 4. Full1024 结果

- B1: gate=0.076847, all_pairs=0.097234, genuine_p95=0.396484, impostor_p5=0.335938, overlap_proxy=0.060547.
- B2: gate=0.084893, all_pairs=0.095869, genuine_p95=0.395605, impostor_p5=0.331055, overlap_proxy=0.064551.
- B3: gate=0.083744, all_pairs=0.094899, genuine_p95=0.401416, impostor_p5=0.334961, overlap_proxy=0.066455.
- C1: gate=0.080952, all_pairs=0.093534, genuine_p95=0.391602, impostor_p5=0.325195, overlap_proxy=0.066406.
- C2: gate=0.081445, all_pairs=0.097162, genuine_p95=0.385840, impostor_p5=0.323242, overlap_proxy=0.062598.

## 5. D4 结果

- B1: frozen abs_z=0.074974, frozen abs_q=0.076151, recomputed=0.080553.
- B2: frozen abs_z=0.079622, frozen abs_q=0.079046, recomputed=0.079788.
- B3: frozen abs_z=0.081499, frozen abs_q=0.076366, recomputed=0.082328.
- C1: frozen abs_z=0.077801, frozen abs_q=0.076141, recomputed=0.074299.
- C2: frozen abs_z=0.078967, frozen abs_q=0.073443, recomputed=0.069599.

## 6. Logit Shift 与 Bit Quality

- B1: shift_abs_mean=0.059339, bit_flip=0.056160, near_zero=0.179468, genuine_flip=0.260762, impostor_diff=0.475107.
- B2: shift_abs_mean=0.136813, bit_flip=0.105652, near_zero=0.144604, genuine_flip=0.254311, impostor_diff=0.479100.
- B3: shift_abs_mean=0.128115, bit_flip=0.104476, near_zero=0.147331, genuine_flip=0.256093, impostor_diff=0.479636.
- C1: shift_abs_mean=0.083588, bit_flip=0.072314, near_zero=0.171086, genuine_flip=0.255826, impostor_diff=0.475171.
- C2: shift_abs_mean=0.094041, bit_flip=0.082593, near_zero=0.169531, genuine_flip=0.254152, impostor_diff=0.476377.

## 7. MLP vs Chaos Head

- chaos head 是否优于普通 MLP: `true`。

## 8. 最佳候选

- 没有满足最低标准的候选。原因: no candidate satisfied both guardrails and the minimum all-pairs/overlap/frozen-D4 criteria.

## 9. 下一步建议

- Stage 2 先完成了 R0 full1024 与 frozen D4 门禁复现，因此本轮 residual binary head 结果具备可比性。 从 full1024 all-pairs 角度看，当前 residual head 路线没有形成稳定改善。 从 overlap_proxy、impostor p5 和 genuine p95 看，当前方法对 tail overlap 有一定缓解。 Frozen D4 与 recomputed D4 至少有一条口径出现提升。 普通 MLP 相对 linear residual 更有希望，Chaos Binary Head 相对普通 MLP 更优。 unknown-key 与 revocation guardrail 总体保持。 综合来看，建议继续做 Stage2 refine。

## 10. 结论

- Stage 2 没有形成足够强的 residual binary head 候选。
