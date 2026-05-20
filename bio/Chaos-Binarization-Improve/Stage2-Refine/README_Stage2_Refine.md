# README Stage2-Refine

1. 本目录是 Chaos-Binarization-Improve 的 Stage2-Refine。
2. 本阶段只 refine C2 类 chaos binary head，不训练 backbone。
3. 输入来自 frozen iter2 embeddings、Stage2-BinaryHead 结果和 Final-D4-Freeze。
4. `results/` 下保存 full1024、frozen D4、recomputed D4、unknown guardrail、hard negative 与最终决策文件。
5. 运行方式:

```bash
cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve/Stage2-Refine
PYTHONDONTWRITEBYTECODE=1 python run_stage2_refine.py
```

6. 主要查看 `results/stage2_refine_summary.csv`、`results/stage2_refine_decision_report.json` 和 `reports/stage2_refine_report.md`。
7. 如果存在 deployable candidate，可以考虑进一步做 stability；如果只存在 diagnostic candidate 或 unknown 仍不过线，优先继续 guardrail refine 或转向 RawBinary-Backbone-TailImprove。
8. 当前结论: Stage2-Refine 已先完成 R0 full1024 与 frozen D4 门禁复现，因此本轮 conservative chaos head 结果具备可比性。 C2_base_repro 没有完全贴近 Stage 2 的 C2，但仍能提供有价值的对照。 降低 rho 对 unknown 恢复或结构保守化有帮助，降低 alpha 显示出一定帮助。 preserve 与 far-sign consistency 对 far-bit flip 约束更有效，hard negative 对 impostor low-tail 有一定帮助。 从 full1024 all-pairs 与 overlap_proxy 看，当前 refine 路线仍未超过 R0 基线。 从 frozen D4 与 recomputed D4 看，当前方法没有稳定保住 Stage 2 C2 的优势。 unknown-key 与 revocation guardrail 至少有部分组恢复到可接受区间。 综合来看，更适合转向 RawBinary-Backbone-TailImprove。 当前没有满足最低标准的 Stage2-Refine 候选。
