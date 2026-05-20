# StageB-FreezeBN-v3

本目录用于基于 aligned iter2_mix checkpoint，围绕 `freeze BN` 继续细化稳定微调实验。

本阶段目标：

1. 保持 `R0_eval` / `Z0_aligned_no_train` 复现；
2. 复刻并细化 `S4_freeze_bn_50b`；
3. 比较更少 step、更低 lr、以及 freeze BN + preservation；
4. 重点把 `frozen D4` 从 `0.07546633825944171` 压回 `0.0745` 以下。

本阶段限制：

1. 只写本目录；
2. 不改旧目录；
3. 不用 `best_hashing_model.pth`；
4. 不做 key-conditioned、Lyapunov、强 tail loss；
5. 不改 `Final-D4-Freeze`。

输入资源：

1. `stageB_loader_align` 的 aligned checkpoint 与决策报告；
2. `stageB_refine_v2` 的 summary / drift / checkpoint trace；
3. baseline train/test embeddings；
4. `Final-D4-Freeze` 配置与 frozen 结果；
5. 训练图像目录 `/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`。

输出资源：

1. `checkpoints/`
2. `embeddings/`
3. `results/`
4. `reports/stageB_freezebn_v3_report.md`

运行方式：

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_freezebn_v3
PYTHONDONTWRITEBYTECODE=1 python run_stageB_freezebn_v3.py
```

下一步判断原则：

1. 若 `Z0_aligned_no_train` 失败，则回到 LoaderAlign；
2. 若出现 `stable_candidate` 或 `tail_ready_candidate`，可考虑进入 `StageB-Refine-Tail`；
3. 若出现 `deploy_candidate`，可考虑进入 `StageC small full training`；
4. 若全部实验仍不能把 frozen D4 压到 `0.0745` 以下，则继续做 freeze-BN stability fix，不恢复强 tail 训练。
