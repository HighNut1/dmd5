# Unknown-key Risk Audit Report

## 1. 目的

本阶段不训练模型，也不提出新方法，而是专门复核 Pareto-Analysis V1 中低 EER 后处理点的 unknown-key 风险是否真实存在，是否稳定，以及在固定认证阈值下是否仍会产生错误 key 误接受。

## 2. 审计对象

- 当前主CTM
- 后处理低EER点
- 后处理保守修正点
- freeze BN短步数点
- rank+imp点

## 3. Unknown-key EER 复现

- 当前可靠性感知混沌CTM主方案: observed=0.0, reference=0.0, source_mode=score_records_reconstructed.
- embedding后处理修正模块低EER点: observed=0.0022840722495894913, reference=0.0024055829228243025, source_mode=score_records_reconstructed.
- embedding后处理修正模块保守修正点: observed=4.679802955665025e-05, reference=9.35960591133005e-05, source_mode=score_records_reconstructed.
- freeze BN短步数微调点: observed=0.0, reference=0.0, source_mode=score_records_reconstructed.
- 轻量排序与异类距离下限点: observed=0.0, reference=0.0, source_mode=score_records_reconstructed.

## 4. Fixed-threshold Unknown FAR

主指标采用 `unknown_impostor_accept_rate` 作为 fixed unknown FAR，因为它直接对应错误 key 下的假接受概率。

- 当前可靠性感知混沌CTM主方案: tau=0.14738588109612466, fixed_unknown_far=0.0, status=ok.
- embedding后处理修正模块低EER点: tau=0.1423370586335659, fixed_unknown_far=0.0, status=ok.
- embedding后处理修正模块保守修正点: tau=0.15202953577041625, fixed_unknown_far=0.0, status=ok.
- freeze BN短步数微调点: tau=0.14717723935842514, fixed_unknown_far=0.0, status=ok.
- 轻量排序与异类距离下限点: tau=0.14704253122210503, fixed_unknown_far=0.0, status=ok.

## 5. Score Distribution

参考 `plots/unknown_score_distribution.png` 与 `plots/unknown_score_ecdf.png`。若分布左尾向较小距离聚集，就意味着错误 key 更容易落入接受区。

## 6. Bootstrap CI

参考 `plots/unknown_bootstrap_ci.png`。如果 95% CI 持续高于或跨越 0.001 guardrail，则说明风险不是单次偶然波动。

## 7. Risky Pair Analysis

参考 `results/risky_pairs_report.csv`。其中 `record_type=aggregate` 行给出每个方法在 fixed threshold 下的 accepted unknown 与 near-threshold unknown 汇总。

## 8. 与 bit flip / overlap 的关系

PostLow 在认证 EER 上有收益，但它同时伴随更高的 bit flip、较差的 overlap 以及更差的 all-pairs/full1024 指标。这支持“后处理扰动破坏二值结构并外溢到 unknown-key 风险”的判断。

## 9. Risk Status

- 当前可靠性感知混沌CTM主方案: safe (status=safe; reason=unknown_eer_and_fixed_threshold_metrics_within_guardrail; accepted_unknown=0; near_threshold=0).
- embedding后处理修正模块低EER点: rejected (status=rejected; reason=unknown_guardrail_failed_and_multiple_structure_drifts:full1024_gate_eer_worse,allpairs_eer_worse,overlap_proxy_worse,bit_flip_vs_R0_high; accepted_unknown=0; near_threshold=0).
- embedding后处理修正模块保守修正点: safe (status=safe; reason=unknown_eer_and_fixed_threshold_metrics_within_guardrail; accepted_unknown=0; near_threshold=0).
- freeze BN短步数微调点: safe (status=safe; reason=unknown_eer_and_fixed_threshold_metrics_within_guardrail; accepted_unknown=0; near_threshold=0).
- 轻量排序与异类距离下限点: safe (status=safe; reason=unknown_eer_and_fixed_threshold_metrics_within_guardrail; accepted_unknown=0; near_threshold=0).

重点回答：postprocess_correction_low_eer_unsafe 不应作为最终方案保留。

## 10. 对 Pareto 分析的影响

PostLow 应继续保留为 Pareto 中的 informative but infeasible point，而不是最终候选。下一版 Pareto 表建议新增 `fixed_unknown_far`、`bootstrap_unknown_ci` 和 `unknown_risk_status` 字段。

## 11. 结论

低 EER 后处理点的风险评估必须回到 score-level unknown 审计；当前更合理的结论是把它视为有解释价值但不可部署的诊断点。
