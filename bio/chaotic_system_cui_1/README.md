# chaotic_system_cui_1

这版实验把 `bio/models` 里“直接从图像学哈希”的思路，收束成一个更贴近你设想的两层结构：

1. 复用 `bio/chaotic_system_2` 已训练好的 `ResNet50 + ArcFace + 512d` embedding
2. 在 embedding 之上训练一个“密钥调制的神经混沌变换模块”

核心更新公式：

```text
s0 = W0 z
ut = mu(k) * sigmoid(st) * (1 - sigmoid(st))
rt = tanh(Wr (2 * sigmoid(st) - 1) + Ur (g(k) * ut) + b(k))
st+1 = (1 - alpha) * st + alpha * rt
c = tanh(beta * Wo sT)
```

训练目标包含：

- same-key same-user 匹配
- same-key different-user 分离
- same-user different-key 不可关联
- STE Hamming-aware bit consistency / margin
- nearby-key 分离
- trajectory Lyapunov proxy
- quantization / bit balance / decorrelation

## 目录

```text
bio/chaotic_system_cui_1/
├── config.py
├── data/
│   ├── key_utils.py
│   ├── pair_dataset.py
│   └── protocol.py
├── models/
│   ├── chaotic_transform.py
│   └── losses.py
├── pipeline/
│   ├── eval_utils.py
│   ├── run_train.py
│   ├── run_eval.py
│   ├── run_beta_sweep.py
│   └── run_eval_beta_sweep.py
└── results/
```

## 最小工作流

训练：

```bash
python bio/chaotic_system_cui_1/pipeline/run_train.py
```

评测：

```bash
python bio/chaotic_system_cui_1/pipeline/run_eval.py
```

评测时扫 `beta_eval`：

```bash
python bio/chaotic_system_cui_1/pipeline/run_eval_beta_sweep.py \
  --checkpoint bio/chaotic_system_cui_1/results/checkpoints/keyed_neural_chaos_v1_try1.pth
```

固定 beta 训练扫描：

```bash
python bio/chaotic_system_cui_1/pipeline/run_beta_sweep.py \
  --experiment-prefix beta_scan \
  --mode fixed \
  --beta-values 1,2,4,8 \
  -- --epochs 5 --batch-size 128
```

如果只想先做快速冒烟：

```bash
python bio/chaotic_system_cui_1/pipeline/run_train.py --epochs 2 --max-train-samples 512
```
