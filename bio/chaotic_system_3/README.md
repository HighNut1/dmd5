# chaotic_system_3

`chaotic_system_3` 将指纹模板保护拆成两层：

1. 固定长度指纹 embedding 层
2. 混沌驱动的模板保护层

当前目录默认复用 `bio/chaotic_system_2` 已训练好的 `ResNet50 + ArcFace + 512d` embedding checkpoint，把主要实验重心放在：

- `chaos permutation + IoM`
- `chaos permutation + orthogonal projection + RNLSH`
- `dual-threshold` 二值化增强
- `reliable bit / weighted matching` 增强
- `revocation / unlinkability / unknown-key / stolen-key` 评测

## 目录

```text
bio/chaotic_system_3/
├── README.md
├── config.py
├── data/
│   ├── protocol.py
│   ├── split_utils.py
│   └── loaders.py
├── embedding/
│   ├── export_features.py
│   ├── feature_cache.py
│   └── eval_raw_embedding.py
├── chaos/
│   ├── chaos_maps.py
│   ├── seed_manager.py
│   ├── chaos_utils.py
│   ├── permutation.py
│   ├── projection.py
│   └── lyapunov.py
├── protection/
│   ├── iom.py
│   ├── rnlsh.py
│   ├── dual_threshold.py
│   ├── bit_reliability.py
│   ├── weighted_matcher.py
│   └── template_io.py
├── pipeline/
│   ├── run_export_embeddings.py
│   ├── run_analyze_reliability.py
│   ├── run_build_iom_templates.py
│   ├── run_build_dual_threshold_templates.py
│   ├── run_build_rnlsh_templates.py
│   ├── run_eval_security.py
│   ├── run_eval_revocation.py
│   └── run_compare_methods.py
├── checkpoints/
├── results/
└── scripts/
```

## 默认工作流

1. 导出 train/test embeddings

```bash
python bio/chaotic_system_3/pipeline/run_export_embeddings.py
```

2. 评估 raw embedding baseline

```bash
python bio/chaotic_system_3/embedding/eval_raw_embedding.py
```

3. 构建 IoM 保护模板

```bash
python bio/chaotic_system_3/pipeline/run_build_iom_templates.py
```

4. 分析 reliable bit / weighted matching

```bash
python bio/chaotic_system_3/pipeline/run_analyze_reliability.py
```

5. 构建 RNLSH 保护模板

```bash
python bio/chaotic_system_3/pipeline/run_build_rnlsh_templates.py
```

6. 构建 dual-threshold 保护模板

```bash
python bio/chaotic_system_3/pipeline/run_build_dual_threshold_templates.py
```

7. 评估 security / revocation

```bash
python bio/chaotic_system_3/pipeline/run_eval_security.py --scheme iom
python bio/chaotic_system_3/pipeline/run_eval_security.py --scheme iom --reliable-top-k 768 --user-subset-size 512 --use-weighted-match
python bio/chaotic_system_3/pipeline/run_eval_security.py --scheme rnlsh
python bio/chaotic_system_3/pipeline/run_eval_security.py --scheme dual_threshold
python bio/chaotic_system_3/pipeline/run_eval_revocation.py --scheme iom
```

8. 比较不同方法

```bash
python bio/chaotic_system_3/pipeline/run_compare_methods.py
python bio/chaotic_system_3/pipeline/run_compare_methods.py --reliable-top-k 768 --user-subset-size 512 --use-weighted-match
```

## 设计原则

- embedding 与 protection 解耦，便于快速切换混沌映射、版本号、key 和模板方案
- protection 层默认在导出的 embedding 上反复实验，不重新训练网络
- 可靠位筛选与加权匹配是可插拔增强，不强行绑死在主线里
- `--use-weighted-match` 现在支持单独开启，不要求同时启用 bit selection
- security 报告不仅包含 EER / AUC，也覆盖 `unknown-key`、`stolen-key` 与 `cross-version` 指标
