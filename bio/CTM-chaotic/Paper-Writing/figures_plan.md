# Figures Plan

## Figure 1: Main stolen-key EER comparison

- 输入 CSV：`Paper-Results/plots_data/plot_main_stolen_eer_bar.csv`
- 横纵轴：x 轴为 method，y 轴为 stolen-key EER (%)
- 展示方法：Random CTM、PRNG CTM、A-best pure chaos、Train confidence_mean、R7、Final D4，以及必要的对照和消融行
- 图注建议：Comparison of stolen-key EER across baselines, ablations, and the frozen final method.
- 想表达的结论：Final D4 在当前 protected-template 路线中给出最低主指标。

## Figure 2: Method evolution curve/bar

- 输入 CSV：`Paper-Results/plots_data/plot_method_evolution.csv`
- 横纵轴：x 轴为 stage order，y 轴为 stolen-key EER (%)
- 展示方法：Random CTM、PRNG CTM、A-best pure chaos、Train confidence_mean、R7、Final D4
- 图注建议：Stepwise performance evolution from random CTM to the frozen final D4 method.
- 想表达的结论：收益是逐步叠加形成的，reliability 与 D4 refine 都有贡献。

## Figure 3: Security metrics comparison

- 输入 CSV：`Paper-Results/plots_data/plot_security_metrics.csv`
- 横纵轴：左图或左轴显示 EER (%)，右图或右轴显示 revocation
- 展示方法：Random CTM、A-best、Train confidence_mean、R7、Final D4、KC-NCT、D4 continuous、D4 soft-binary
- 图注建议：Joint comparison of stolen-key EER, unknown-key EER, and revocation across protected-template methods.
- 想表达的结论：Final D4 以较低 stolen-key EER 同时保持 unknown-key 与 revocation guardrail。

## Figure 4: Prefix stability comparison

- 输入 CSV：`Paper-Results/plots_data/plot_prefix_stability.csv`
- 横纵轴：x 轴为 seed prefix，y 轴为 `large_100` stolen-key EER (%)
- 展示方法：Final D4、R7、Train confidence_mean、A-best、Random baseline
- 图注建议：Frozen multi-prefix stability of protected-template methods.
- 想表达的结论：Final D4 的收益不是单一 prefix 偶然现象。

## Figure 5: Binarization ablation

- 输入 CSV：`Paper-Results/plots_data/plot_binarization_ablation.csv`
- 横纵轴：x 轴为 method / template type，y 轴为 EER (%)，辅图可展示 unknown/revocation
- 展示方法：full hard binary、best full continuous、best full soft-binary、D4 hard-binary CTM、D4 continuous CTM、D4 soft-binary CTM
- 图注建议：Binarization comparison under full matching and protected-template CTM settings.
- 想表达的结论：full matching 与 protected CTM 的最优模板类型并不相同，当前 protected-template 仍保留 D4 hard-binary CTM。

## Figure 6: RankFusion-Fix diagnostic

- 输入 CSV：`Paper-Results/plots_data/plot_rankfusion_fix.csv`
- 横纵轴：主图为 method vs stolen-key EER (%)，辅图为 selected low/high ratio
- 展示方法：old constant-current、constant stable_fixed_rank、A-best pure chaos、train-global fixed、Final D4
- 图注建议：Effect of removing hidden bit-index bias from rank fusion.
- 想表达的结论：旧 constant 强结果来自 hidden index bias，修复后 Final D4 的结果更可信。
