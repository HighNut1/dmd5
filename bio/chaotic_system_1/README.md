# chaotic_system_1

这一版实验不再把“全局混沌”当成目标，而是把 Lyapunov / 混沌系统的想法改写成更适合二值化训练的受控局部扩张正则。

核心思路：
- 主干网络保持稳定，避免把传感器噪声和对齐误差一起放大。
- 只在最后的二值化头上引入局部扩张约束。
- 同类方向尽量稳定，不希望局部扩张过强。
- 异类方向尤其是难负样本方向允许适度放大。
- 扩张主要作用在接近零阈值的临界 bit，因为这些 bit 最容易在 `sign` 时翻转。

当前目录结构：
- `base/config.py`：实验路径与超参数。
- `base/local_expansion_model.py`：模型与受控局部扩张损失。
- `base/local_expansion_train.py`：训练入口。
- `base/local_expansion_test.py`：原始哈希与 CTM 评测入口。
- `checkpoints/`：保存模型权重。
- `results/`：后续保存评测结果。

这套骨架和原有 `bio/chaotic_system` 是并行关系：
- `bio/chaotic_system` 更像“混沌阈值 / tau 偏移”路线。
- `bio/chaotic_system_1` 先专注“局部扩张正则”路线。

建议下一步：
1. 先跑 `local_expansion_model.py` 的点火测试，确认前向与反向传播正常。
2. 再跑 `local_expansion_train.py`，先观察训练日志里的 `loss_pos`、`loss_neg` 和 `positive_pairs`。
3. 稳定后再补评测脚本，对比 `bio/annealing` 与 `bio/chaotic_system` 的结果。

常用命令：

```bash
python /root/autodl-tmp/cui/bio/chaotic_system_1/base/local_expansion_train.py
```

```bash
python /root/autodl-tmp/cui/bio/chaotic_system_1/base/local_expansion_test.py
```

如果要显式指定权重：

```bash
python /root/autodl-tmp/cui/bio/chaotic_system_1/base/local_expansion_test.py \
  --model-weights /root/autodl-tmp/cui/bio/chaotic_system_1/checkpoints/local_expansion/local_expansion_v1_best.pth
```
