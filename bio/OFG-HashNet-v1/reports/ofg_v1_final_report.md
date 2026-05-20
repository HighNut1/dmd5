# OFG-HashNet-v1 Clean Ablation Report

## Executive Summary

- DataHub correctly attached: `True`
- Label remap correct: `True`
- Dataloader smoke passed: `True`
- R0 replay valid: `True`
- Best experiment: `G2_OFG_multichannel` / `epoch001`
- Best frozen D4 EER: `0.0740952380952381`
- Minimum pass: `False`
- Diagnostic candidate: `True`
- Deploy candidate: `False`
- Strong candidate: `False`

## DataHub And Labels

- 本轮只使用 DataHub/v1 的 `fvc2004_current_finetune_train.csv` 和 `fvc2004_current_final_test.csv`。
- 未使用 FVC2002/FVC2006/NIST14；未做 SSL；未生成新增强图。
- CE 训练标签使用 split-local label remap：70 个 FVC2004 train `global_finger_id` 映射到 `0..69`。
- `global_label_int/global_finger_id/local_finger_id` 只保留在 metadata/embedding 中用于追踪。

## R0 Replay

- R0 frozen D4 EER: `0.07266174055829228`
- R0 full1024 EER: `0.07816091954022988`
- R0 allpairs EER: `0.0927801724137931`
- R0 overlap proxy: `0.056689453124999956`
- 该链路用于确认 OFG-v1 评估与 DataHub readiness 的 R0 replay 在容差内保持一致。

## Checkpoint Results

| group | checkpoint | frozen D4 EER | full1024 EER | allpairs EER | overlap | bit flip | selected flip | min pass | diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| G0_R0_replay | r0_replay | 0.07266174055829228 | 0.07816091954022988 | 0.0927801724137931 | 0.056689453124999956 | 0.0 | 0.0 | `True` | `True` |
| G1_RGB_train_control | epoch001 | 0.07627586206896553 | 0.0812807881773399 | 0.0918462643678161 | 0.056689453124999956 | 0.026114908854166667 | 0.02514105902777778 | `False` | `True` |
| G2_OFG_multichannel | epoch001 | 0.0740952380952381 | 0.07865353037766831 | 0.08987068965517242 | 0.060595703124999956 | 0.05773518880208333 | 0.05628797743055555 | `False` | `True` |
| G3_OFG_dualstream_gate | epoch001 | 0.07889490968801313 | 0.07651888341543514 | 0.09489942528735633 | 0.05966796874999991 | 0.032491048177083336 | 0.031684027777777776 | `False` | `True` |

## OFG Diagnostics

- G2 uses a 6-channel input: RGB + orientation_sin + orientation_cos + quality.
- G3 uses a lightweight prior branch and sigmoid gate with a learnable alpha scalar.
- `ofg_prior_diagnostic.csv` records prior branch activity, gate statistics, alpha, prior feature norm, and gate saturation.

## Security

- Unknown/revocation security is marked `reused_anchor` in this clean ablation.
- Because checkpoint-specific security was not run, no checkpoint is allowed to be marked deploy candidate in this round.

## Answers

1. DataHub was correctly attached through standard images and prior npz paths.
2. Label remap is correct and CE labels are contiguous `0..69`.
3. R0 replay is reproduced within the configured tolerance if the R0 row remains close to the anchor metrics.
4. G1 RGB control checks whether the training flow alone changes the baseline.
5. G2 multichannel validity is judged by its frozen D4/full1024/allpairs metrics and drift guardrails.
6. G3 dualstream gate validity is judged by metrics plus gate/prior diagnostics.
7. Prior/gate usage is visible through prior branch active, prior feature norm, gate mean/std, alpha, and saturation ratio.
8. full1024, Final-D4, allpairs, and overlap changes are in `checkpoint_trace_eval.csv` and summarized above.
9. New false accepts are tracked via `new_FA_count` and compared with `corrected_FA_count`.
10. Bit drift is controlled only if `bit_flip_vs_R0 <= 0.01` and `selected_bit_flip_vs_R0 <= 0.005`.
11. Recommend external supervised pretrain: `True`.
12. Recommend NIST14 SSL: `True`.
13. Recommend OFG-v2 attention: `True`.
14. Stop reason: ``.
