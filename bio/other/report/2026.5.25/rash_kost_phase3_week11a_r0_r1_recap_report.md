# RASH-KOST Phase 3 复盘报告：Week11A R0/R1 Minimal

生成日期：2026-05-25  
阶段目录：`bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1`

## 1. 执行结论

Week11A 已按第三阶段计划完成：

```text
R0_WEEK9F_REPLAY
R1_MINIMAL_A2_STE_STABLE
```

需要明确区分两个层面的结论：

```text
execution_pass = true
candidate_pass = false
r1_signal_grade = fail
allow_week11b_r2 = false
allow_week11b_r3_r4 = false
```

也就是说，本阶段工程执行成功，R0 replay 通过，R1 也完成了固定 800-step/fold 的最小训练；但 R1 候选没有通过预注册 gate，不能进入 R2/R3/R4。

核心结果如下：

| 指标 | R0 / Week9F baseline | R1 minimal | 变化 |
|---|---:|---:|---:|
| holdout GAR | 0.2032877604 | 0.4550781250 | 上升 |
| holdout FAR | 0.0224358974 | 0.1915064103 | 严重上升 |
| holdout genuine flip | 0.3783789741 | 0.3092363146 | 相对下降 18.27% |
| holdout impostor flip | 0.4682686743 | 0.4119643513 | 下降，变差 |
| wrong-key GAR | 0.0 | 0.0 | 未退化 |
| primary no-key GAR | 0.0 | 0.0 | 未退化 |

一句话总结：

```text
R1 证明了模型内可学习二值头可以降低 same-finger flip，
但也证明当前 loss/sampler/anchor 组合会严重破坏 impostor separation，
导致 secure-template FAR 失控。
```

## 2. 协议与安全边界

Week11A 保持了 Week10E 冻结的边界：

| 项目 | 结果 |
|---|---:|
| primary fold policy | Week9F native 3-fold |
| training_run | true |
| backbone_training | false |
| device | cuda |
| cpu_fallback_used | false |
| DB2_accessed | false |
| DB1_final_used_for_training | false |
| DB1_final_used_for_selection | false |
| old_directories_modified | false |
| external_download | false |
| teacher_guided_branch_enabled | false |

R1 明确没有启用：

```text
source_consistency_loss
DANN / domain adversarial loss
teacher loss
ranking auxiliary
local ridge/orientation branch
dynamic stored mask
helper metadata
calibration module
hard-negative mining as training bias
DB1 final tuning
```

checkpoint 策略符合计划：只保存 3 个 minimal R1 head checkpoint，不保存 raw biometric bits、protected templates 或 helper metadata。

## 3. R0 Replay 结果

R0 完全复现 Week9F 主基线：

| 指标 | 数值 |
|---|---:|
| GAR | 0.20328776041666666 |
| FAR | 0.022435897435897436 |
| wrong-key GAR | 0.0 |
| wrong-key FAR | 0.0 |
| primary no-key GAR | 0.0 |
| genuine flip | 0.37837897406684035 |
| impostor flip | 0.46826867432336183 |

R0 gate：

```text
GAR_tolerance_pass = true
FAR_tolerance_pass = true
wrong_key_pass = true
primary_no_key_pass = true
r0_replay_pass = true
```

因此，Week11A 的 evaluator、pair reconstruction、keyed transform 和 Week9F native split 对齐没有发现问题。

## 4. R1 Minimal 设置

R1 使用 Week10E 冻结的最小结构：

```text
input: frozen A2 1024D prebinary z
head: LayerNorm(1024) -> Linear(1024,1024) -> GELU -> Dropout(0.05) -> Linear(1024,768)
train binary: tanh(alpha * logits), alpha = 2.0
eval binary: sign(logits)
```

训练配置：

```text
steps = 800
optimizer = AdamW
lr = 1e-3
weight_decay = 1e-4
grad_clip = 5.0
one fixed seed per fold
no hyperparameter search
no holdout-based early stopping
```

允许 losses：

```text
L_same
L_imp
L_ent
L_q
L_A2
```

source-balanced sampler 只作为 data hygiene 使用，没有改变 holdout 或 selection set。

## 5. R1 评估结果

R1 汇总指标：

| 指标 | 数值 |
|---|---:|
| holdout GAR | 0.455078125 |
| holdout FAR | 0.19150641025641027 |
| DB1 final diagnostic GAR | 0.5547619047619048 |
| DB1 final diagnostic FAR | 0.1755942841880342 |
| fold GAR mean | 0.45761775251599235 |
| fold GAR std | 0.08996394442044715 |
| fold FAR mean | 0.17242647058823532 |
| fold FAR std | 0.06429850158070184 |
| worst fold GAR | 0.3411716171617162 |
| worst fold FAR | 0.2610294117647059 |
| wrong-key GAR | 0.0 |
| primary no-key GAR | 0.0 |

按 fold：

| fold | GAR | FAR | wrong-key GAR | current genuine flip | DB1 genuine flip |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.3411716172 | 0.1458333333 | 0.0 | 0.3557117363 | 0.2727864583 |
| 1 | 0.5602310231 | 0.2610294118 | 0.0 | 0.2717094692 | 0.2440011161 |
| 2 | 0.4714506173 | 0.1104166667 | 0.0 | 0.3117727726 | 0.2737242684 |

R1 的正信号是真实存在的：

```text
same-finger flip relative reduction = 18.27%
GAR absolute gain = +0.25179
wrong-key/no-key remained 0
```

但它同时造成严重负信号：

```text
FAR absolute increase = +0.16907
impostor flip dropped to 0.41196
fold FAR std = 0.06430
DB1 diagnostic FAR = 0.17559
```

所以 R1 的 `fail` 判定是正确的。

## 6. Gate 判定

Week10E/Week11A 预注册 gate 要求：

```text
R1_A: GAR > 0.23, FAR <= 0.023, wrong-key = 0, no-key = 0
R1_B: GAR >= 0.2132877604, FAR <= 0.0224358974, flip reduction >= 10%, wrong-key/no-key not degraded
R1_C: flip reduction >= 10%, GAR insufficient, and no FAR/security break
fail: GAR not improved, flip not reduced, FAR rises, or wrong-key/no-key breaks
```

本次 R1：

```text
GAR improved = true
flip reduced = true
wrong-key/no-key broken = false
FAR rises = true
```

因此：

```text
r1_signal_grade = fail
allow_week11b_r2 = false
allow_week11b_r3_r4 = false
```

这也是本阶段最重要的纪律约束：不能因为 GAR 上升和 flip 下降就跳过 FAR gate。

## 7. 当前问题清单

按优先级整理：

### 问题 1：R1 FAR 爆炸

```text
FAR: 0.0224 -> 0.1915
```

这是最严重问题，直接导致 R1 失败。

### 问题 2：impostor flip 过低

```text
R0 impostor flip = 0.4683
R1 impostor flip = 0.4120
```

不同手指之间的二值码变得过于相似，离理想的接近随机翻转约 0.5 更远。

### 问题 3：same-finger stability 与 impostor separation 失衡

R1 成功优化了 same-finger stability，但没有守住 different-finger separation。GAR 和 FAR 同时上升，说明当前 loss 组合把“接受更多 genuine”的同时也打开了大量 impostor。

### 问题 4：A2 geometry preserve 不足

当前 `lambda_A2 = 0.1` 未能守住 C0/A2 的 impostor 几何。更重要的是，现有 A2 preserve 主要是样本级 anchor，对 pairwise geometry drift 的约束可能不足。

### 问题 5：hard-negative / tail identity 可能继续主导错误

Week10C 已发现：

```text
hard_negative_cluster = true
identity_tail_cluster = true
domain_drift_actionable = true
fold_variance_warning = true
```

R1 可能进一步放大这些 false accept，但目前还没有做 R1 专门的 false-accept overlap audit。

### 问题 6：fold variance 大

```text
fold GAR std = 0.08996
fold FAR std = 0.06430
worst fold FAR = 0.26103
```

这说明 R1 不只是平均指标失败，而且 fold 间行为很不稳定。

### 问题 7：训练目标与 secure-template 目标不完全对齐

R1 训练优化 soft bit correlation、entropy、quantization 和 A2 anchor，但最终评估是：

```text
keyed transform + 32-bit block accept + erasure-weighted decoder
```

训练端没有直接惩罚 block-level false accept 或 decoder accept ratio 上移。

## 8. 阶段性解释

当前最合理的解释是：

```text
R1 学到了稳定码，但不是安全稳定码。
```

它把同一手指的码拉近了，降低了 genuine flip；但在这个过程中，不同手指的码也被拉近，导致 impostor flip 降低、false accept 大量增加。

这不是纯负结果。它说明：

```text
模型内可学习二值化确实有能力改变 bit stability；
但当前最小 loss 配方没有足够约束 impostor entropy / pairwise geometry / block-level FAR。
```

换句话说，RASH-KOST 的方向没有被完全否定，但 R1-minimal 这条配置不能直接扩展到 R2。

## 9. 下一步建议

下一阶段不应直接进入 R2。建议先新增一个 no-training 阶段：

```text
Week11B-R1FailureAttributionAudit-v1
```

定位：

```text
problem attribution + literature triage
不训练
不访问 DB2
不使用 DB1 final 做选择
不解锁 R2/R3/R4
```

优先审计问题：

```text
1. R0 reject -> R1 accept 的 false accept pair 列表；
2. R1 false accepts 是否集中在 Week10C hard-negative / tail identities；
3. R1 与 C0/A2 的 pairwise geometry drift；
4. bit entropy、bit balance、bit correlation、effective independent bits；
5. security block accept ratio 分布是否整体上移；
6. fold-wise FAR 爆炸是否由少数 identity 或 source pair 主导；
7. L_same / L_imp / L_A2 的训练曲线是否显示 loss 失衡。
```

配套文献筛选应围绕：

```text
deep supervised hashing 的 trivial solution / high bit correlation；
bit balance / decorrelation / entropy regularization；
hard negative mining 与 false accept constrained metric learning；
pairwise geometry preserving distillation；
secure-template / biometric hashing 中的 similarity leakage 与 block-level loss。
```

只有完成 failure attribution 后，才应该决定是否设计 R1-fix、重新定义 R2 入口，或者停止当前训练线转 paper pack。

## 10. 关键文件索引

| 文件 | 用途 |
|---|---|
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/week11a_decision.json` | Week11A 总决策 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/r0_replay_summary.json` | R0 replay gate |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/r1_cv_eval_summary.json` | R1 CV 汇总 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/r1_fold_eval_summary.csv` | R1 fold 明细 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/r1_bit_stability_audit.csv` | bit stability 审计 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/results/r1_security_audit.json` | wrong-key / no-key / helper 安全审计 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/reports/week11a_r0_r1_minimal_report.md` | 原始阶段报告 |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/checkpoints/fold0_R1_MINIMAL_A2_STE_STABLE.pt` | R1 fold0 minimal head checkpoint |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/checkpoints/fold1_R1_MINIMAL_A2_STE_STABLE.pt` | R1 fold1 minimal head checkpoint |
| `bio/newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1/checkpoints/fold2_R1_MINIMAL_A2_STE_STABLE.pt` | R1 fold2 minimal head checkpoint |

## 11. 最终判断

Week11A 的结论应写成：

```text
R0 replay passed.
R1 minimal training completed.
R1 candidate failed due to FAR explosion.
R1 shows same-finger stability can be improved, but current loss destroys impostor separation.
Do not enter R2.
Proceed to R1 failure attribution and literature triage before any further training.
```

