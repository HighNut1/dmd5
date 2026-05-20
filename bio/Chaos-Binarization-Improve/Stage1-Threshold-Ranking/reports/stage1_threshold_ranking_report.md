# Stage1 Threshold-Ranking Report

## 1. 目的

本阶段基于 Stage 0 的 hard-binary 诊断结果，优先尝试缓解 near-zero、tail overlap 和 impostor low-tail，而不改 backbone、Final D4 或任何旧目录结果。

## 2. 数据与基线复现

- train/test embedding 已读取；R0 full1024 reproduced = `true`。
- Final D4 large_100 stolen-key reproduced = `true`。
- R0 gate full1024 EER(frozen protocol) = `0.078161`，R0 all-pairs full1024 EER = `0.092780`，R0 overlap_proxy = `0.056689`。
- R0 frozen D4 abs_z stolen-key EER = `0.072893`。

## 3. 方法

- T1: global per-bit threshold。
- T2: global per-bit threshold + stronger quantization。
- T3: reliability-aware threshold。
- T4: weak sample-adaptive threshold delta=0.05。
- T5: weak sample-adaptive threshold delta=0.10。
- 损失由 pair ranking、impostor floor、genuine、quantization、balance 和 threshold regularization 组成。

## 4. Full1024 结果

- T1: EER=0.096264, genuine_p95=0.397461, impostor_p5=0.338867, overlap_proxy=0.058594.
- T2: EER=0.094181, genuine_p95=0.387695, impostor_p5=0.329102, overlap_proxy=0.058594.
- T3: EER=0.092493, genuine_p95=0.392578, impostor_p5=0.333984, overlap_proxy=0.058594.
- T4: EER=0.093678, genuine_p95=0.388721, impostor_p5=0.333984, overlap_proxy=0.054736.
- T5: EER=0.094720, genuine_p95=0.392578, impostor_p5=0.333984, overlap_proxy=0.058594.

## 5. D4 结果

- T1: frozen abs_z=0.079388, frozen abs_q=0.078171, recomputed=0.081463.
- T2: frozen abs_z=0.080402, frozen abs_q=0.077363, recomputed=0.077195.
- T3: frozen abs_z=0.072833, frozen abs_q=0.073816, recomputed=0.076391.
- T4: frozen abs_z=0.072836, frozen abs_q=0.076222, recomputed=0.074841.
- T5: frozen abs_z=0.073089, frozen abs_q=0.078803, recomputed=0.078235.

## 6. Tail 与 bit quality 分析

- T1: near_zero=0.191772, genuine_flip=0.266595, impostor_diff=0.473016.
- T2: near_zero=0.185693, genuine_flip=0.259461, impostor_diff=0.459952.
- T3: near_zero=0.191345, genuine_flip=0.264052, impostor_diff=0.470316.
- T4: near_zero=0.181234, genuine_flip=0.261736, impostor_diff=0.470219.
- T5: near_zero=0.171977, genuine_flip=0.259819, impostor_diff=0.471426.

## 7. Threshold 分析

- T1: abs_tau_mean=0.075787, abs_tau_p95=0.208252, abs_tau_max=0.357217.
- T2: abs_tau_mean=0.081451, abs_tau_p95=0.208338, abs_tau_max=0.369407.
- T3: abs_tau_mean=0.005980, abs_tau_p95=0.012611, abs_tau_max=0.087730.
- T4: abs_tau_mean=0.026088, abs_tau_p95=0.030671, abs_tau_max=0.035616.
- T5: abs_tau_mean=0.051334, abs_tau_p95=0.060328, abs_tau_max=0.067829.

## 8. 最佳候选

- 没有满足最低标准的候选。原因: no candidate satisfied both guardrails and the minimum full1024/overlap improvements.

## 9. 下一步建议

- Stage 1 先完成了 R0 门禁复现，因此本轮结果可以作为后续判断的有效参考。 从 full1024 角度看，当前阈值路线出现了可见改善。 从 overlap_proxy 与 tail 指标看，当前方法对 tail overlap 有一定缓解。 Frozen D4 和 recomputed D4 整体没有稳定受益。 unknown-key 与 revocation guardrail 总体保持。 综合来看，更适合转向 Stage 2 Chaos Binary Head 继续推进。

## 10. 结论

- Stage 1 没有形成足够强的阈值路线候选。
