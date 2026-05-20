# chaotic_system_2

`chaotic_system_2` 是一个新的两层式指纹模板保护实验目录：

1. `embedding/` 负责学习稳定的固定长度指纹 embedding
2. `chaos/ + protection/` 负责用户/版本相关的混沌模板保护层

当前实现按照下面的主线组织：

- Backbone: `ResNet50`
- Metric head: `ArcFace`
- Embedding dim: `512`
- Route A: `chaos permutation + IoM template`
- Route B: `chaos permutation + orthogonal projection + RNLSH template`

## 目录说明

```text
bio/chaotic_system_2/
├── README.md
├── config.py
├── data/
├── embedding/
├── chaos/
├── protection/
├── pipeline/
├── checkpoints/
├── results/
└── scripts/
```

## 默认数据协议

- 训练集：`bio/data/processed/FVC2004enhance/train`
- 测试集：`bio/data/processed/FVC2004core/test`
- 测试协议：每个测试用户第 1 张图像做 enrollment，后续图像做 probe

## 推荐工作流

1. 训练 embedding baseline

```bash
python bio/chaotic_system_2/pipeline/run_train_embedding.py
```

2. 导出 train/test embedding

```bash
python bio/chaotic_system_2/pipeline/run_export_embeddings.py
```

3. 构建 IoM 保护模板

```bash
python bio/chaotic_system_2/pipeline/run_build_templates_iom.py
```

4. 构建 RNLSH 保护模板

```bash
python bio/chaotic_system_2/pipeline/run_build_templates_rnlsh.py
```

5. 评测 security / revocation / unlinkability

```bash
python bio/chaotic_system_2/pipeline/run_eval_security.py --scheme iom
python bio/chaotic_system_2/pipeline/run_eval_security.py --scheme rnlsh
python bio/chaotic_system_2/pipeline/run_compare_versions.py --scheme iom
```

## 当前实现的设计取舍

- 训练阶段只优化 embedding 层，模板保护层不参与反向传播
- embedding 与 protection 解耦，便于快速切换 chaos map、seed 策略、版本号与模板类型
- 安全评测覆盖：
  - standard same-version matching
  - `unknown-key`
  - `stolen-key`
  - `cross-version revocation`
  - `cross-version unlinkability`

## 输出位置

- embedding checkpoint: `bio/chaotic_system_2/checkpoints/`
- 导出 embedding: `bio/chaotic_system_2/results/embeddings/`
- 构建模板: `bio/chaotic_system_2/results/templates/`
- 安全评测: `bio/chaotic_system_2/results/security/`

## 说明

- `ResNet50 + ArcFace` 是当前目录的第一版 baseline，优先保证工程闭环和可复现实验入口。
- 若后续要替换为更复杂的指纹 backbone，可以保留 `chaos/` 与 `protection/` 层不变，只替换 `embedding/` 即可。
