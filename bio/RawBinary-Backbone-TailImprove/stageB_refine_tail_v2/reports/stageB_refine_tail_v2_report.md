# StageB-Refine-Tail-v2 Report

## 1. 目的

本阶段只在 FreezeBN 与 Rank+Imp 两个已知 tradeoff 点之间做小范围 checkpoint interpolation 和极弱 tail 微调，不做大规模训练，也不引入强 embedding 后处理。

## 2. 输入与门禁

- R0 reproduced: True
- A_eval reproduced: True
- B_eval reproduced: True
- interpolation skipped missing B: False
- selected A checkpoint: /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3/checkpoints/Trace_S4_like_batch20.pth
- selected B checkpoint: /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine_tail/checkpoints/T5_b20_rank_imp005_batch10.pth

## 3. Checkpoint Interpolation

- Interp_AB_coarse[a000]: gate=0.078325, allpairs=0.091667, overlap=0.057666, frozenCTM=0.072663, unknown=0.000000, revocation=0.409105, bitflip=0.009090, status=safe_frontier_candidate
- Interp_AB_coarse[a100]: gate=0.078982, allpairs=0.091631, overlap=0.057666, frozenCTM=0.072777, unknown=0.000000, revocation=0.409105, bitflip=0.009159, status=safe_frontier_candidate
- Interp_AB_coarse[a200]: gate=0.078818, allpairs=0.091667, overlap=0.058594, frozenCTM=0.072854, unknown=0.000000, revocation=0.409103, bitflip=0.009253, status=safe_frontier_candidate
- Interp_AB_coarse[a300]: gate=0.078818, allpairs=0.091703, overlap=0.057617, frozenCTM=0.072874, unknown=0.000000, revocation=0.409103, bitflip=0.009355, status=safe_frontier_candidate
- Interp_AB_coarse[a400]: gate=0.078982, allpairs=0.091631, overlap=0.056689, frozenCTM=0.072878, unknown=0.000000, revocation=0.409104, bitflip=0.009440, status=safe_frontier_candidate
- Interp_AB_coarse[a500]: gate=0.078818, allpairs=0.092780, overlap=0.055762, frozenCTM=0.072823, unknown=0.000000, revocation=0.409105, bitflip=0.009587, status=safe_frontier_candidate
- Interp_AB_coarse[a600]: gate=0.078818, allpairs=0.092816, overlap=0.056689, frozenCTM=0.072954, unknown=0.000000, revocation=0.409105, bitflip=0.009688, status=safe_frontier_candidate
- Interp_AB_coarse[a700]: gate=0.078982, allpairs=0.092708, overlap=0.056689, frozenCTM=0.072957, unknown=0.000000, revocation=0.409105, bitflip=0.009749, status=safe_frontier_candidate
- Interp_AB_coarse[a800]: gate=0.078982, allpairs=0.092816, overlap=0.055762, frozenCTM=0.073074, unknown=0.000000, revocation=0.409107, bitflip=0.009831, status=safe_frontier_candidate
- Interp_AB_coarse[a900]: gate=0.078818, allpairs=0.092816, overlap=0.056689, frozenCTM=0.073153, unknown=0.000000, revocation=0.409106, bitflip=0.009941, status=safe_frontier_candidate
- Interp_AB_coarse[a1000]: gate=0.078161, allpairs=0.092816, overlap=0.055762, frozenCTM=0.072969, unknown=0.000000, revocation=0.409106, bitflip=0.010018, status=safe_frontier_candidate

本轮 interpolation 没有出现 deploy/near-deploy 候选。

## 4. Ultra-light Tail Micro-training

- V2_T1[batch5]: gate=0.078982, allpairs=0.091523, overlap=0.057666, frozenCTM=0.072895, unknown=0.000000, revocation=0.409108, bitflip=0.009216, status=safe_frontier_candidate
- V2_T1[batch10]: gate=0.078654, allpairs=0.091667, overlap=0.057617, frozenCTM=0.072745, unknown=0.000000, revocation=0.409113, bitflip=0.009261, status=safe_frontier_candidate
- V2_T1[last]: gate=0.078654, allpairs=0.091667, overlap=0.057617, frozenCTM=0.072745, unknown=0.000000, revocation=0.409113, bitflip=0.009261, status=safe_frontier_candidate
- V2_T2[batch5]: gate=0.078982, allpairs=0.092888, overlap=0.057666, frozenCTM=0.072936, unknown=0.000000, revocation=0.409114, bitflip=0.009269, status=safe_frontier_candidate
- V2_T2[batch10]: gate=0.079146, allpairs=0.093139, overlap=0.056641, frozenCTM=0.072913, unknown=0.000000, revocation=0.409123, bitflip=0.009420, status=safe_frontier_candidate
- V2_T2[last]: gate=0.079146, allpairs=0.093139, overlap=0.056641, frozenCTM=0.072913, unknown=0.000000, revocation=0.409123, bitflip=0.009420, status=safe_frontier_candidate
- V2_T3[batch5]: gate=0.078489, allpairs=0.091703, overlap=0.056738, frozenCTM=0.072744, unknown=0.000000, revocation=0.409104, bitflip=0.009188, status=safe_frontier_candidate
- V2_T3[batch10]: gate=0.078489, allpairs=0.091595, overlap=0.057666, frozenCTM=0.072668, unknown=0.000000, revocation=0.409104, bitflip=0.009204, status=safe_frontier_candidate
- V2_T3[last]: gate=0.078489, allpairs=0.091595, overlap=0.057666, frozenCTM=0.072668, unknown=0.000000, revocation=0.409104, bitflip=0.009204, status=safe_frontier_candidate
- V2_T4[batch5]: gate=0.078489, allpairs=0.091703, overlap=0.057666, frozenCTM=0.072949, unknown=0.000000, revocation=0.409104, bitflip=0.009147, status=safe_frontier_candidate
- V2_T4[batch10]: gate=0.078325, allpairs=0.091774, overlap=0.058594, frozenCTM=0.073146, unknown=0.000000, revocation=0.409105, bitflip=0.009237, status=safe_frontier_candidate
- V2_T4[last]: gate=0.078325, allpairs=0.091774, overlap=0.058594, frozenCTM=0.073146, unknown=0.000000, revocation=0.409105, bitflip=0.009237, status=safe_frontier_candidate

## 5. Pareto V1.1 Guardrail Evaluation

- deploy_candidate_available=False
- near_deploy_candidate_available=False
- safe_frontier_candidate_available=True

## 6. Best Candidate

- group=A_eval, tag=A, status=safe_frontier_candidate, frozenCTM=0.072663, overlap=0.057666, bitflip=0.009090

## 7. Tradeoff Analysis

当前结果仍需围绕三个方向理解：一是是否保住较低的 frozen CTM stolen-key EER；二是是否继续维持 Rank+Imp 方向上更好的 overlap；三是是否引入新的 bit flip 或 unknown 风险。若某个点只在其中一个方向改善，而另一个方向回退，它就更适合作为 tradeoff 证据，而不是最终 deploy 候选。

## 8. 下一步建议

interpolation 没有找到优于现有 FreezeBN 点的 deploy/near-deploy 折中点，最佳 alpha 仍回到 0.0。 ultra-light microtrain 进一步产生了若干 safe-feasible 点，但仍未跨过 deploy guardrail。 本次搜索没有出现 deploy candidate。 由于当前只看到 tradeoff/safe-frontier 改善而没有 near-deploy 候选，建议停止继续 Tail refine，并把结论写成 Pareto tradeoff。 无论是否继续训练，本阶段产生的新点都应追加到 Pareto V1.1 表，再统一判断是否进入 safe feasible frontier。

## 9. 结论

尚未找到 deploy 或 near-deploy 候选，建议停止继续 tail refine，并将结果写成 Pareto tradeoff 结论。
