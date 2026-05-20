# StageB-Refine-v2

本目录用于基于 LoaderAlign 已确认的 `aligned checkpoint` 做稳定微调验证实验。

本阶段只做：

1. `R0_eval` 基线复现；
2. `Z0_aligned_no_train` 门禁；
3. low-lr original loss 稳定性验证；
4. preservation / sign-preserve 稳定性验证；
5. 轻量 tail-aware loss 诊断。

本阶段不做：

1. 不改旧目录；
2. 不改 `Final-D4-Freeze`；
3. 不使用 `/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth`；
4. 不做 key-conditioned protected template；
5. 不做 Lyapunov loss；
6. 不把结果直接写成 final。

输入资源包括：

1. `stageA` / `stageB` / `stageB_refine` / `stageB_loader_align` 的结果文件；
2. Stage A baseline train/test embeddings；
3. `Final-D4-Freeze` 配置与 frozen 结果；
4. LoaderAlign 找到的 aligned iter2_mix checkpoint；
5. 训练数据根目录 `/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`。

输出文件主要位于：

1. `checkpoints/`
2. `embeddings/`
3. `results/`
4. `reports/stageB_refine_v2_report.md`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine_v2
PYTHONDONTWRITEBYTECODE=1 python run_stageB_refine_v2.py
```

是否可以进入下一步的判断原则：

1. 若 `Z0_aligned_no_train` 不复现，则回到 LoaderAlign；
2. 若出现 `stable_candidate` 或 `tail_ready_candidate`，可继续进入更细的 tail 修正；
3. 若出现 `deploy_candidate`，可考虑进入 `StageC small full training`；
4. 若轻量 tail loss 依然破坏 D4 / unknown / revocation，则继续修训练稳定性，不进入长程训练。
