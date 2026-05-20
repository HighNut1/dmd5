# README Stage2 Binary Head

1. 本目录是 Chaos-Binarization-Improve 的 Stage 2。
2. 本阶段只训练 residual binary head，不训练 backbone。
3. 输入来自 frozen iter2 embeddings，以及 Stage 0 / Stage 1 diagnostics。
4. `results/` 下保存 full1024、frozen D4、recomputed D4、bit quality、logit shift 与最终决策文件。
5. 运行方式:

```bash
cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-BinaryHead
PYTHONDONTWRITEBYTECODE=1 python run_stage2_binary_head.py
```

6. 主要查看 `results/stage2_summary.csv`、`results/stage2_decision_report.json` 和 `reports/stage2_binary_head_report.md`。
7. 如果 best candidate 同时满足 guardrail，并且 full1024 all-pairs、overlap 与 frozen D4 abs_q 优于基线，可以考虑进入 Stage 3；否则优先考虑 refine 或 backbone-tail training。
8. 当前结论: Stage 2 先完成了 R0 full1024 与 frozen D4 门禁复现，因此本轮 residual binary head 结果具备可比性。 从 full1024 all-pairs 角度看，当前 residual head 路线没有形成稳定改善。 从 overlap_proxy、impostor p5 和 genuine p95 看，当前方法对 tail overlap 有一定缓解。 Frozen D4 与 recomputed D4 至少有一条口径出现提升。 普通 MLP 相对 linear residual 更有希望，Chaos Binary Head 相对普通 MLP 更优。 unknown-key 与 revocation guardrail 总体保持。 综合来看，建议继续做 Stage2 refine。 当前没有满足最低标准的 Stage 2 候选。
