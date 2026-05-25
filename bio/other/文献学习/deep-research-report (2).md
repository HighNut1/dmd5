# 基于 Week11A 与 Week11B 归因的 R1b 预注册方案研究报告

## 执行摘要

基于你已经完成的 Week11A/Week11B 审计，当前最重要的结论不是“R1 没有价值”，而是 **R1 学到了 genuine stability，但同时破坏了 impostor separation、bit 独立性与 A2/R0 几何边界**。你提供的 Week11B 结果已经把问题定位得非常清楚：新增 `R0 reject -> R1 accept` impostor pairs 达到 1304，对应 FAR 爆炸；impostor flip 从约 0.4669 降到约 0.4106；effective rank proxy 从约 28.47 掉到约 17.00；impostor block accept-rate 还上升了约 0.169。就机制而言，这不是“多训一点”能解决的问题，而是一个 **loss / sampler / geometry / protected-domain mismatch** 的组合失败。基于这些证据，最合理的修复策略不是直接进入 R2/R3/R4，而是在 Week11C 先冻结一个严格受限的 **R1b** 规格，再用 Week11D 做最小可解释的 A/B ablation。  

文献层面也非常一致。AAAI 2018 的 deep supervised hashing 论文明确指出，pairwise / triplet hashing 容易出现 **trivial solution 与高相关 bit**；NeurIPS 2017 DSDH、ICCV 2017 HashNet、IJCAI 2020 DPN 和 CVPR 2018 DCH 分别从离散约束、continuation、polarization 与 Hamming-aware loss 角度说明：**二值码学习如果只追求“更像离散码”而不显式控制冗余与 impostor margin，会得到不安全的高相关码**。Sampling Matters、DAML、Focal Loss 则共同说明 hard negative / easy negative 失衡会让训练目标被 easy impostors 主导。RKD 与 SPKD 又进一步说明：当 point-wise anchor preserve 不够时，**pairwise geometry preserve** 往往比单样本蒸馏更能守住相对关系。与此同时，BioDeepHash、Deep Secure Quantization、Fuzzy Commitments 警告和 2024 的 pre-image 风险分析都说明：**保护域中的相似性如果保留得太“可利用”，会产生相似性泄漏与攻击面**。这意味着第一轮 R1b 应先做 **Impostor-Guarded** 与 **Geometry-Preserved** 两个受限候选；block-level FAR-aware surrogate 先列为保留项，不建议在第一轮就一起上线。citeturn1search14turn15view5turn14view4turn14view1turn14view5turn14view2turn14view3turn14view10turn16view0turn14view6turn14view11turn20search0turn16view1turn15view3turn16view4turn15view4turn22view0turn22view1

下面的推荐是：**先跑 R1b-A（Impostor-Guarded），再按同一预注册 gate 评估是否需要 R1b-B（Geometry-Preserved）**。如果 GPU 资源充足，你也可以并行训练 A/B，但实验解释仍应按“先 A、后 B”的逻辑来写，不能事后把结果拼接成一个新的未预注册方案。

| 候选方案 | 改动项 | 目标失败模式 | 关键实现细节 | 预期指标变化 | 主要风险 | 是否允许进入 R2 条件 |
|---|---|---|---|---|---|---|
| **R1b-A Impostor-Guarded** | 更强的 impostor loss、safe hard-impostor sampling、bit balance/variance/covariance 正则 | same-loss overdominance、hard-negative concentration、bit collapse / high correlation | 冻结 backbone；head 结构不变；训练只改 sampler 与 head-side loss；train-fold only hard pool；source-balanced quotas；不改 evaluator | FAR 明显下降；impostor flip 回升；effective rank 恢复；GAR 较 R1 回落但应高于 R0 | impostor 约束过强会压垮 GAR；hard pool 若不够稳会引入假 hard pairs | **仅当** GAR ≥ 0.23、FAR ≤ 0.023、wrong/no-key = 0、impostor flip ≥ 0.45、effective rank ≥ 24、block accept-rate Δ ≤ +0.02 |
| **R1b-B Geometry-Preserved** | pairwise A2/R0 geometry preserve、RKD/SPKD-style relational loss、asymmetric impostor clamp | A2/R0 geometry drift、hard-negative endpoint concentration、impostor ranking collapse | 冻结 backbone；head 结构不变；teacher 为 frozen R0/A2 cached relations；不引入新 teacher branch；只用 train-fold pairwise targets | FAR 下降；top hard impostors 不再被进一步拉近；block accept-rate 下移；GAR 可能高于 R0、低于 R1 | 过度锚定到 R0 会抹掉 genuine stability 改善；pairwise losses 在小 batch 上波动更大 | **同上**；若 geometry 指标明显改善但 GAR/FAR 未达门槛，不允许进 R2，只允许考虑 A+B |
| **R1b-A+B 可选** | A 与 B 的低权重组合 | mixed failure 且 A/B 单独各有信号 | 只在 A 或 B 单独把 FAR 明显拉回、但仍未过 gate 时使用 | 可能兼顾 FAR 与 GAR | 相互干扰、解释困难、预注册复杂度上升 | 不作为第一轮；只有 A 或 B 单独跑过后才允许 |

## 现有证据与不可逾越约束

你的 Week11B audit 已经把下一步设计空间锁得非常窄：允许的修法只有四类——**更强的 `L_imp` / 更安全的 impostor sampling、pairwise A2 geometry preserve、bit entropy/effective-rank regularization、block-level FAR-aware surrogate**；仍然禁止 **R2/R3/R4、teacher branch、DB2、DB1 final selection、full RASH-KOST、local ridge branch、source consistency loss、ranking auxiliary、dynamic stored mask、helper metadata**。这意味着 R1b 只能是一个 **head-side、loss-side、sampler-side 的约束修复**，不能借题发挥扩展成新的多分支系统。

在实现层面，以下约束必须写入 Week11C 规格并逐方案满足：

| 审计约束 | R1b-A 满足方式 | R1b-B 满足方式 |
|---|---|---|
| 不访问 DB2 | 只使用 Week9F 原生 3-fold train/holdout manifests | 同左 |
| 不用 DB1 final 做训练/选择/阈值拟合 | DB1 final 最多 post-hoc diagnostic-only，且不进入 go/no-go | 同左 |
| 不修改旧目录 | 新建 `Week11C/Week11D` 目录，仅写新结果与新 ckpt | 同左 |
| py_compile 必须通过 | runner 与 `src/*.py` 训练前强制 preflight | 同左 |
| backbone 冻结 | 复用 Week11A frozen backbone；只训练 head | 同左 |
| evaluator/threshold 不变 | keyed transform、32-bit block accept、erasure-weighted decoder 全部复用 Week11A | 同左 |
| 不输出 raw bits/helper/template | 仅保存 head ckpt、summary json/csv、审计日志 | 同左 |
| 无 teacher branch | 无额外可学习 teacher；A 不用 teacher | B 仅使用 frozen R0/A2 pairwise caches，**不是** trainable teacher branch |
| 无 source consistency / ranking auxiliary | 只允许 sampler 中 source-balanced quotas | 同左 |
| DB1 final 不参与决策 | 诊断结果仅附录展示 | 同左 |

你的 Week11B literature triage 已经把相关研究分成 high-correlation hashing、hard-negative mining、pairwise distillation、bit decorrelation 与 biometric template protection 几个桶；下面的 R1b 设计就是在这份 triage 与矩阵的基础上，把“可参考方向”收束成“可预注册的具体算法”。fileciteturn0file0 fileciteturn0file1

## 文献归纳与设计原则

AAAI 2018 的那篇论文几乎就是对你当前失效模式的直接理论注解：作者明确指出，deep supervised hashing 中常用的 pair-wise loss 与 triplet loss 容易产生 **trivial solution**，并在实践中导致 **highly correlated bits**；他们观察到 bit correlation 会使增加码长的收益迅速衰减。NeurIPS 2017 的 DSDH 则强调，最后一层直接受离散约束、并同时利用 pairwise 与 classification supervision，可以减少“先学连续特征、再硬二值化”带来的错位。HashNet 进一步用 continuation 处理 sign activation 的 ill-posed gradient，而 DPN 把输出从 0 推开，用 polarization loss 改善 near-zero bits；DCH 又把损失写到 Hamming-ball / Hamming-radius 的检索目标上，强调 continuous objective 与 Hamming-space retrieval 之间的鸿沟。把这些工作合起来看，结论很清楚：**R1b 不应该把重点再放在“更强二值化”本身，而应该优先放在 bit redundancy / impostor margin / Hamming-aware safety 上。**citeturn1search14turn15view5turn14view4turn14view1turn14view5

在 hard negative 这条线上，ICCV 2017 的 Sampling Matters 说明“样本选择和损失函数一样重要”，distance-weighted sampling 可以比传统采样更稳定、更信息充分；CVPR 2018 的 DAML 进一步指出，easy negatives 不能被简单忽略，因为它们可以成为逼近 hard region 的素材；Focal Loss 则从另一侧说明，如果 easy negatives 数量极大，loss 会被它们淹没，必须显式地 down-weight easy cases。结合你 Week11B 的 `hard_negative_concentration=true` 与 `top5 false-accept endpoint share≈0.70`，A 候选最自然的做法不是上 adversarial generator，而是一个 **train-fold only 的 safe hard-impostor pool + focal-style hard-pair weighting**。这样既吸收了 hard-negative 文献的要点，又不越出 Week11B 允许的边界。citeturn14view2turn14view3turn14view10

关于几何保真，RKD 明确把蒸馏对象从 point-wise activation 改为 **relations among examples**，并给出 distance-wise 与 angle-wise distillation；SPKD 则用 pairwise similarity matrix 监督 student，使其在自己的表示空间里保留 teacher 的 pairwise similarities，而不是逐点模仿 teacher embedding。对你现在的场景而言，这一类工作恰好对应 Week11B 的 `a2_geometry_drift=true`：R1 不是没有 anchor preserve，而是 **sample-level preserve 不足以守住 pairwise impostor geometry**。此外，WACV 2023 的 unified FRM+FPAD 还给了一个重要提醒：当两个目标依赖的特征层级差异很大时，naive shared multi-head 会出现显著次优，因为 micro-texture 与 global semantic face features 并不一致。这个结论对你也重要：**不要在第一轮就把 geometry preserve 和 block-level surrogate 一股脑塞到同一大损失里。**citeturn16view0turn14view6turn19view0

anti-collapse 的文献也能直接转成 R1b 的可实现正则。VICReg 用 variance threshold 与 covariance regularization 显式避免 collapse；Barlow Twins 则把 cross-correlation 推向 identity matrix，以“同样本两视图相近 + 不同维度去冗余”为目标；RankMe 进一步指出，representation effective rank 本身就是一个有用的无监督超参选择信号。对你来说，这意味着 **不必在训练中显式做昂贵的 full effective-rank eigendecomposition**；在 head-only 的 R1b 里，用 `balance + variance floor + covariance penalty` 作为训练 surrogate，同时把 effective rank 当评估门槛，是更实际、也更符合预注册精神的做法。citeturn14view11turn20search0turn16view1

安全模板保护文献则告诉我们“该做什么”和“绝对不要做什么”。BioDeepHash 的中心思想是：先让同一身份映射到 **stable code**，再做 cryptographic hashing，而且尽量避免依赖 ECC；DSQ 进一步指出，**similarity leakage between original distance and hashed distance** 是 secure biometric hashing 的盲点，安全与效用必须共同建模。与之相反，Fuzzy Commitments 那篇工作展示了一个非常直接的失败路径：如果深度模板熵太低，即便 fuzzy commitment 在表面上存在，也可能把攻击者推进到远高于系统 FAR 的成功率。2024 的 pre-image 风险分析和 2014 的 masquerade attack 又进一步强调：**distance preservation / similarity preservation 本身就是攻击面**，尤其在 protected space 里更危险。对 R1b 的直接含义是：**B 候选的 teacher target 不能来自 keyed/protected-domain block decisions；它应该来自 train-fold 内 frozen R0/A2 的 pre-key relations，并且最好是 asymmetric clamp，不去逼迫“精确重现 protected-domain distance”。**citeturn15view3turn16view4turn15view4turn22view0turn22view1

综合这些论文，R1b 的设计原则可以压缩成四条。第一，第一轮优先修 **hard impostor + bit collapse + pairwise geometry**，而不是扩大系统复杂度。第二，强二值化不是主药，最多只是辅药；DPN/HashNet/DCH 的启发要谨慎用。第三，teacher 只能是 **frozen relation cache**，不能变成 trainable teacher branch。第四，所有采样、margin、teacher target 都必须限制在 **train fold only**，否则就会越权到 holdout/DB1 final/DB2 的禁区。citeturn14view1turn14view4turn14view5turn16view4turn22view0

## 共享设置与验收门槛

为了让 A 与 B 真正具有可比性，建议先把共享定义固定下来。设冻结 backbone 为 \(f_{\theta_0}\)，输出 1024 维表示；trainable head \(h_\phi\) 保持 Week11A 同结构不变，输出 \(K=768\) 维 logits \(g=h_\phi(f_{\theta_0}(x))\)。采用 relaxed binary code

\[
u=\tanh(\beta g), \quad \beta>0,
\]

默认 \(\beta=3\)；如果未指定，建议保持 Week11A 的 head 架构完全不变，仅改 loss 与 sampler。对任意两样本 \(i,j\)，定义 relaxed soft-Hamming 距离为

\[
d(i,j)=\frac{1}{2K}\sum_{k=1}^{K}(1-u_{ik}u_{jk}).
\]

这个定义在 \(\beta\) 足够大时近似归一化 Hamming distance，并且对 STE/tanh head 可导。Evaluator、keyed transform、32-bit block accept 和 erasure-weighted decoder 一律保持 Week11A 不变，任何候选都 **不得** 调整 block threshold、decoder 参数或 evaluator 流程。这样的“结构固定、loss/sampler 可变”方案，与 DSDH/HashNet 的“binary codes must be treated as a first-class training object”以及 VICReg/Barlow Twins 的“anti-collapse by explicit regularization”逻辑是一致的。citeturn15view5turn14view4turn14view11turn20search0

如果未指定，训练超参建议如下：

| 项目 | 未指定时建议 |
|---|---|
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Gradient clip | 1.0 |
| Warmup | 50 steps |
| 总训练步数 | 800 steps / fold |
| 学习率 | A: \(3\times 10^{-4}\)；B: \(2\times 10^{-4}\) |
| LR schedule | cosine decay to \(3\times 10^{-5}\) |
| Dropout | 0.05，保持 Week11A |
| 初始化 | **默认从 scratch 重跑 head**，使用与 Week11A 对齐的折内固定 seed；不建议 first-pass warm-start 到失败的 R1 ckpt |
| Checkpoint policy | 每 fold 仅保存最后一个 head checkpoint；不做 best-model 选择 |

验收标准建议分成 **硬 gate** 与 **诊断 guardrail**。只有硬 gate 全部满足，才允许讨论 Week11E/R2 预注册；否则一律 `allow_r2=false`。

| 指标 | 建议硬 gate | 说明 |
|---|---|---|
| GAR | \(\ge 0.23\) | 高于 R0，并对 R1b 有实质意义 |
| FAR | \(\le 0.023\) | 不得高于 Week9F/R0 基线数量级 |
| wrong-key GAR | 0 | 必须保持 |
| no-key GAR | 0 | 必须保持 |
| genuine flip reduction | \(\ge 10\%\) 相对 R0 | 保留 R1 的核心收益 |
| impostor flip | \(\ge 0.45\) | 至少回到接近 R0 的随机分离水平 |
| effective rank proxy | \(\ge 24\) | 约等于 R0 的 84% 左右，避免再次塌缩 |
| mean abs offdiag bit corr | \(\le 0.22\) | 不允许回到 R1 的高相关状态 |
| impostor block accept-rate delta vs R0 | \(\le +0.02\) | block-level mismatch 不得残留明显上移 |
| worst-fold FAR | \(\le 0.05\) | 约束 fold instability |

这里的 effective rank 与 bit corr 不需要在训练中直接作为全部目标函数的一部分，但必须在 holdout evaluation 中成为 **预注册 guardrail**。这是因为 RankMe 与 anti-collapse literature 都强调 rank / redundancy 更适合作为稳定的外部质量指标，而不是在每一步都做高成本求解。citeturn16view1turn14view11turn20search0

## 候选方案算法细节与预注册草案

### Impostor-Guarded

Impostor-Guarded 的设计目标是先解决 Week11B 中最直接的三件事：`same_loss_overdominance=true`、`hard_negative_concentration=true`、`bit_collapse_or_high_correlation=true`。这一路线主要借鉴 Sampling Matters 的“采样与目标同等重要”、Focal Loss 的“easy negatives 不能支配梯度”，以及 VICReg/Barlow Twins 的 anti-collapse 正则。citeturn14view2turn14view10turn14view11turn20search0

默认总目标写成：

\[
L_A=
\lambda_s L_{\text{same}}
+\lambda_{ir} L_{\text{imp-rand}}
+\lambda_{ih} L_{\text{imp-hard}}
+\lambda_{bal}L_{\text{bal}}
+\lambda_{var}L_{\text{var}}
+\lambda_{cov}L_{\text{cov}}
+\lambda_q L_q
+\lambda_{A2}L^{\text{sample}}_{A2}.
\]

其中，

\[
L_{\text{same}}=\frac{1}{|\mathcal P_s|}\sum_{(i,j)\in\mathcal P_s} d(i,j),
\]

这是 genuine stability 主项，但权重不应再大到吞掉整个目标。

对 impostor，建议分成随机池与 hard pool 两部分。随机 impostor loss 为

\[
L_{\text{imp-rand}}
=
\frac{1}{|\mathcal P_{ir}|}
\sum_{(i,j)\in\mathcal P_{ir}}
\Big[\max(0,m^{(f)}_{\text{imp}}-d(i,j))\Big]^2,
\]

hard impostor loss 为 focal-style hinge：

\[
L_{\text{imp-hard}}
=
\frac{1}{|\mathcal P_{ih}|}
\sum_{(i,j)\in\mathcal P_{ih}}
(1-d(i,j))^\gamma
\Big[\max(0,m^{(f)}_{\text{imp}}-d(i,j))\Big]^2.
\]

默认 \(\gamma=2\)，范围建议 \(1\le \gamma \le 3\)。每个 fold 的 impostor margin 用 **train-fold only** 的 frozen R0 统计定义：

\[
m^{(f)}_{\text{imp}}
=
\operatorname{clip}\left(Q_{0.10}\big(d^{R0}_{\text{imp,train}}\big),\,0.42,\,0.48\right).
\]

这样做有两个好处。第一，它不用 holdout；第二，它让 margin 与 fold 的实际 baseline geometry 对齐，而不是拍脑袋选一个全局常数。

anti-collapse 部分建议不用直接做 eigendecomposition，而用三项简单可实现的 surrogate。设一个 training batch 产生矩阵 \(U\in\mathbb R^{N\times K}\)，第 \(k\) bit 的 batch 均值与标准差分别为 \(\mu_k,\sigma_k\)，中心化协方差矩阵为 \(\Sigma\)。定义

\[
L_{\text{bal}}=\frac{1}{K}\sum_{k=1}^K \mu_k^2,
\]

\[
L_{\text{var}}=\frac{1}{K}\sum_{k=1}^K \Big[\max(0,s_0-\sigma_k)\Big]^2,
\]

\[
L_{\text{cov}}
=
\frac{1}{K(K-1)}
\sum_{p\neq q}\Sigma_{pq}^2.
\]

默认 \(s_0=0.60\)，范围建议 \(0.45\sim0.75\)。量化项建议保持轻量：

\[
L_q=\frac{1}{NK}\sum_{n,k}(1-u_{nk}^2).
\]

这一项不应该加重，因为你当前的问题不是 bit 不够极化，而是 impostor 也被一起拉近；DPN 只说明 polarization loss 能把 bit 从 0 推开，但并没有保证 impostor margin 不会塌。citeturn14view1

如果未指定，A 的权重建议如下：

| 损失项 | 建议默认值 | 允许范围 |
|---|---:|---:|
| \(\lambda_s\) | 0.60 | 0.40 – 0.80 |
| \(\lambda_{ir}\) | 1.00 | 0.80 – 1.20 |
| \(\lambda_{ih}\) | 1.50 | 1.20 – 2.00 |
| \(\lambda_{bal}\) | 0.05 | 0.02 – 0.10 |
| \(\lambda_{var}\) | 0.20 | 0.10 – 0.30 |
| \(\lambda_{cov}\) | 0.10 | 0.05 – 0.20 |
| \(\lambda_q\) | 0.03 | 0.02 – 0.05 |
| \(\lambda_{A2}\) | 0.10 | 0.08 – 0.12 |

A 的 sampler 是这条方案成败的关键。“safe hard impostor”的建议定义是：**只在当前 fold 的 training split 内，用 frozen R0 pre-key soft similarity 建立 hard pool；绝不使用 holdout pair、DB1 final、Week11B false-accept list 直接反哺训练。**具体地，可为每个 anchor 预计算 train-fold 内不同 identity 的 impostor 候选，按 frozen R0 pre-key similarity 排序，保留每个 source bucket（same-source / cross-source）前 \(q_h=10\%\) 或前 \(K_h=20\) 个 hardest partners。每个 epoch 中，hard pool 的采样要满足三条操作性约束：source-balanced（默认 1:1，只在某一桶为空时退化）、identity-endpoint quota cap（任一 endpoint identity 不得超过当 epoch hard-impostor 样本的 15%）、without-lookahead（只允许从缓存池随机抽样，不允许根据当前 holdout 结果回填）。这与 Sampling Matters “distance-weighted / informative sampling”的精神一致，但比 adversarial generator 更稳、更符合你当前边界。citeturn14view2turn14view3turn14view10

训练流程建议保持极简。冻结 backbone、冻结 evaluator、head 结构保持 Week11A 不变；训练从头开始，steps 与 Week11A 对齐为 800/fold；每 step 以 32 个 anchor 为默认单位，为每个 anchor 采样 1 个 positive、1 个 random impostor、1 个 hard impostor，总计约 96 张图像。若显存吃紧，可退到 24 anchors / 72 images。只保存每 fold 最后一个 checkpoint；不做早停，不做 best-by-holdout selection。这样可以最大限度避免“方案有效其实只是 search 有效”。这一点和 A Metric Learning Reality Check 对基准纪律的提醒是一致的。citeturn15view6

A 的保守预期是：FAR 会显著低于 R1，最理想区间是 \(0.02\sim0.05\)，更保守的 first-pass 也至少应落到 \(0.05\sim0.10\)；impostor flip 应回升到 \(0.45\sim0.48\)；effective rank 应恢复到 \(23\sim27\)；mean abs offdiag corr 应从 R1 的约 0.258 拉回到 \(0.21\sim0.23\)；GAR 大概率会低于 R1 但应高于 R0。最大的失败模式有两个：其一，hard impostor 过强导致 genuine 同时被推开，GAR 跌回接近 R0；其二，hard pool 太窄，只学会应付少数 endpoints。对应缓解措施分别是：降低 \(\lambda_{ih}\) 或 \(\gamma\)，以及提高 hard pool 多样性、加大 endpoint quota cap 惩罚。  

可直接写入 Week11C 的预注册文本草案如下：

> **Week11C 预注册草案 — R1b-A Impostor-Guarded**  
> 本候选仅允许修改 head-side loss 与 train-fold only sampler，不修改 backbone、evaluator、keyed transform、decoder 与阈值。允许项仅限于：更强的 impostor loss、safe hard-impostor sampling、bit balance/variance/covariance regularization、保留 Week11A sample-level A2 preserve。hard impostor 仅能由当前 fold 的 training split 中 frozen R0 pre-key similarity 生成；禁止使用 holdout、DB1 final、DB2、Week11B false-accept pair、teacher branch、source consistency loss、local ridge branch、ranking auxiliary、dynamic stored mask、helper metadata。训练输出仅包含每 fold 最后一个 head checkpoint 与 summary，不做 best-model 选择，不写 raw bits/helper/template 文件；训练前必须 py_compile 通过并记录 deterministic seed。  

### Geometry-Preserved

Geometry-Preserved 的核心假设是：**R1 的主要问题不只是码塌缩，而是它把 R0/A2 原本有效的 impostor ranking 和 pairwise geometry 弄坏了。**因此 B 候选不主打更重的 anti-collapse，而是主打 **pairwise relation preserve + asymmetric impostor clamp**。这条线路直接来自 RKD 与 SPKD：不要只蒸馏单点输出，而要蒸馏样本之间的相对结构。citeturn16view0turn14view6

B 的默认目标可以写成：

\[
L_B=
\lambda_s L_{\text{same}}
+\lambda_i L_{\text{imp-rand}}
+\lambda_d L_{\text{RKD-d}}
+\lambda_a L_{\text{RKD-a}}
+\lambda_g L_{\text{geom-imp}}
+\lambda_q L_q
+\lambda_{bal}L_{\text{bal}}.
\]

这里仍然保留一项基础 genuine loss 和一项较轻的随机 impostor loss，但不再使用 sample-level \(L^{sample}_{A2}\)，而改为 relation-based 几何约束。

teacher 建议默认使用 **frozen R0 head logits**；如果没有可用缓存，则退化为 frozen A2 embeddings。关键点在于：teacher target 必须来自 **pre-key internal representation**，而不是 keyed/protected-domain block decisions。这是因为 DSQ、2024 pre-image 风险分析与更早的 similarity/masquerade 攻击文献都在警告：protected-space distance/similarity 过强可利用会带来安全风险。B 只能保“内部几何”，不能去保“保护域相似性”。citeturn16view4turn22view0turn22view1

对于 RKD 距离项，设当前与 teacher 的 batchwise pair distances 分别为 \(D_{ij},D_{ij}^\star\)，并用 batch 的非零平均距离做归一化：

\[
\hat D_{ij}=\frac{D_{ij}}{\mu_D}, \qquad
\hat D_{ij}^\star=\frac{D_{ij}^\star}{\mu_D^\star}.
\]

则

\[
L_{\text{RKD-d}}
=
\frac{1}{|\mathcal P|}
\sum_{(i,j)\in\mathcal P}
\rho\big(\hat D_{ij}-\hat D_{ij}^\star\big),
\]

其中 \(\rho\) 建议使用 Huber loss。

角度项采用 RKD 的三元关系。对 triplet \((i,j,k)\)，定义

\[
A_{ijk}
=
\cos(g_i-g_j,\; g_i-g_k),
\qquad
A^\star_{ijk}
=
\cos(g^\star_i-g^\star_j,\; g^\star_i-g^\star_k),
\]

则

\[
L_{\text{RKD-a}}
=
\frac{1}{|\mathcal T|}
\sum_{(i,j,k)\in\mathcal T}
\rho(A_{ijk}-A^\star_{ijk}).
\]

为了防止 teacher preserve 变成“把所有关系都钉死”，B 还需要一个 **只对 impostor 生效、而且是单侧的** 几何钳位项：

\[
L_{\text{geom-imp}}
=
\frac{1}{|\mathcal P_i|}
\sum_{(i,j)\in\mathcal P_i}
\Big[\max(0,d^\star(i,j)-d(i,j)-\Delta_d)\Big]^2.
\]

它的含义很清楚：如果当前 student 把 impostor pair 拉得比 teacher 近太多，就罚；如果 student 比 teacher 更远，则不罚。这样 genuine pairs 仍然有继续变稳的空间，而 impostor 不会再被无限制地一起拉近。默认 \(\Delta_d=0.02\)，建议范围 \(0.01\sim0.03\)。

如果未指定，B 的权重建议如下：

| 损失项 | 建议默认值 | 允许范围 |
|---|---:|---:|
| \(\lambda_s\) | 0.70 | 0.50 – 0.90 |
| \(\lambda_i\) | 0.80 | 0.60 – 1.00 |
| \(\lambda_d\) | 0.50 | 0.30 – 0.80 |
| \(\lambda_a\) | 0.20 | 0.10 – 0.40 |
| \(\lambda_g\) | 0.80 | 0.50 – 1.00 |
| \(\lambda_q\) | 0.03 | 0.02 – 0.05 |
| \(\lambda_{bal}\) | 0.05 | 0.02 – 0.10 |

B 的采样与 A 不同。它不需要特别重的 hard-impostor anti-collapse quota，而是需要 **teacher-structured quadruplets**。未指定时，建议每 step 采样 16 个 anchor identities；每个 anchor 配 1 个 positive、1 个 teacher-hard impostor、1 个 teacher-easy impostor，共约 64 张图像。teacher-hard impostor 来自 train-fold 内 frozen R0/A2 相似度 top 10% pool；teacher-easy impostor 来自 40–60% quantile，确保 angle constraint 既有“危险负样本”也有“正常负样本”。这样可以为每个 anchor 构造诸如 \((a,p,n_h)\)、\((a,p,n_e)\)、\((a,n_h,n_e)\) 的角度 triplets，同时对 \((a,n_h)\)、\((a,n_e)\) 施加 \(L_{\text{geom-imp}}\)。source-balanced 配额仍然建议保留，但只作为 data hygiene；不加任何 source loss。这个采样思路和 RKD/SPKD 的 relation supervision 一致，同时避免大规模 \(O(B^3)\) 枚举。citeturn16view0turn14view6

B 的保守预期是：如果 A2/R0 geometry drift 确实是主因，它能显著下拉 FAR 和 block accept-rate，并把 hardest impostor ranking 拉回去；但 GAR 往往不会像 R1 那么高，因为 it is deliberately constrained not to move too far from teacher geometry。最理想区间是 FAR 降到 \(0.03\sim0.06\)，更保守 first-pass 是 \(0.06\sim0.12\)；impostor flip 预期回到 \(0.44\sim0.46\) 左右；hard-negative endpoint concentration 与 accepted-impostor drift 应明显下降。最大的风险是过度 anchor：如果 \(\lambda_d,\lambda_g\) 太大，它会退化成“更保守的 R0 replay”，把 R1 的 genuine stability 收益也一起冲掉。对此的缓解手段是：优先减小 \(\lambda_g\) 和 \(\lambda_d\)，而不是先删掉 \(L_{\text{same}}\)。

可直接写入 Week11C 的预注册文本草案如下：

> **Week11C 预注册草案 — R1b-B Geometry-Preserved**  
> 本候选仅允许修改 head-side loss 与 train-fold only teacher-relation cache，不修改 backbone、evaluator、keyed transform、decoder 与阈值。允许项仅限于：pairwise A2/R0 geometry preserve、RKD-style distance/angle relation loss、asymmetric impostor clamp、轻量 random-impostor loss。禁止引入任何 trainable teacher branch；teacher targets 只能由当前 fold 的 frozen R0 logits 或 frozen A2 embeddings 离线缓存得到，且缓存仅来源于 training split。禁止使用 keyed/protected-domain block decisions 作为 teacher supervision；禁止使用 holdout、DB1 final、DB2、source consistency loss、ranking auxiliary、local ridge branch、dynamic stored mask、helper metadata。训练输出仅包含每 fold 最后一个 head checkpoint 与 summary，不做 best-model 选择，不写 raw bits/helper/template 文件；训练前必须 py_compile 通过并记录 deterministic seed。  

### A+B 可选

A+B 不建议作为 first-pass 候选。只有当 A 或 B **单独** 已经显著缩小 FAR（例如相对 R1 至少下降 50%）但仍未达到 `FAR ≤ 0.023` 的 gate 时，才建议启用一个低权重组合版本，例如保留 A 的 hard-impostor + anti-collapse，同时加入 B 的 \(L_{\text{geom-imp}}\) 与一项轻量 \(L_{\text{RKD-d}}\)。原因很简单：如果第一轮就把 A 与 B 合并，你将失去“到底是采样/entropy 修好了问题，还是 geometry preserve 修好了问题”的解释力，而这恰恰是目前最需要保护的 scientific signal。A Metric Learning Reality Check 也提醒，复杂堆叠往往掩盖了真实有效成分。citeturn15view6

## Ablation 设计、时间线与预算

为了保证可复现与可解释，A/B 的实验设计应当尽量小而严谨。建议设三组必跑、一组可选：

| 组别 | 是否训练 | fold | seed | steps / fold | 默认 batch / pair 设计 | checkpoint 数量 | 目的 |
|---|---|---|---|---|---|---:|---|
| **Baseline R1 replay** | 否 | Week9F 原生 3 folds | 无 | 0 | 直接复现 Week11A R1 frozen ckpt | 0 | 验证 evaluator 与 pair tables 未漂移 |
| **R1b-A** | 是 | 同 3 folds | primary seed = 2025 | 800 | 32 anchors × (1 pos + 1 rand imp + 1 hard imp) | 3 | 测试 impostor/entropy 修复是否足够 |
| **R1b-B** | 是 | 同 3 folds | primary seed = 2025 | 800 | 16 anchors × (1 pos + 1 hard imp + 1 easy imp) | 3 | 测试 geometry preserve 是否足够 |
| **R1b-A+B 可选** | 是 | 同 3 folds | 仅在 A/B 有信号后跑 | 800 | 以 A 为主、B 为辅 | 3 | 测试 mixed failure 是否需要组合修复 |

如果 primary seed 某候选通过了 **provisional signal gate**，建议再补一个 confirmatory seed（例如 2026）。provisional signal gate 可以设为：`FAR` 相对 R1 至少下降 50%、`GAR` 不低于 R0、`impostor flip` 至少回升到 0.44、`effective rank` 至少回到 22。只有满足这个 provisional gate 的候选，才值得投入第二个 seed。这样做兼顾了预算与统计纪律，也符合 metric learning literature 对 repeated runs / fair benchmarking 的强调。citeturn15view6

统计检验建议以 **paired decision-level tests** 为主，而不是只看均值。对 genuine accept/reject 与 impostor accept/reject，可在每个 fold 上做 exact McNemar test，比直接比较 FAR/GAR 均值更贴近你真正关心的“同一对 pair 在两个模型之间是否发生了判决翻转”。对连续指标如 impostor flip、bit corr、effective rank proxy、block accept-rate 建议做 **stratified bootstrap**：在每个 fold 内按 pair 进行 10,000 次 bootstrap，报告 delta 的 95% 置信区间；跨 fold 只做 descriptive aggregation，不把小样本 fold-level p-value 当成做决定的唯一依据。  

```mermaid
gantt
dateFormat  YYYY-MM-DD
axisFormat  %m/%d
title Week11C 到 Week11D 的 R1b 时间线示意

section 规格冻结
Week11C 预注册冻结 :a1, 2026-05-26, 2d

section 训练执行
R1 replay hard gate :b1, after a1, 1d
R1b-A Impostor-Guarded :b2, after b1, 2d
R1b-B Geometry-Preserved :b3, after b2, 2d

section 统一评估
GAR FAR flip rank corr block accept 评估 :c1, after b3, 1d

section 决策
是否允许讨论 R2 :d1, after c1, 1d
```

预算方面，按“Week11A 同级别 head-only 训练、3 folds、800 steps/fold”的量级估计，最小可行预算大致如下：

| 方案 | 训练 GPU 小时 | 评估 GPU 小时 | 单卡 wall time 估计 | 新 checkpoint 数量 |
|---|---:|---:|---:|---:|
| R1 replay | 0 | 0.2 – 0.4 | 0.5 – 1 小时 | 0 |
| R1b-A | 1.5 – 2.5 | 0.4 – 0.7 | 2.5 – 4 小时 | 3 |
| R1b-B | 2.0 – 3.0 | 0.5 – 0.8 | 3 – 5 小时 | 3 |
| confirmatory seed for winner | +70% – 100% of winner | +0.3 – 0.5 | +2 – 4 小时 | +3 |
| A+B 可选 | 2.5 – 4.0 | 0.5 – 0.8 | 3.5 – 6 小时 | 3 |

因此，**最小可行 first-pass** 如果只跑 replay + A，大约是 **2–3 GPU hours、3 个新 ckpt、3–5 小时单卡 wall time**。如果你想把 A 与 B 都跑完再决策，则更接近 **5–7 GPU hours、6 个新 ckpt、6–10 小时 wall time**。这些数字是对 Week11A head-only regime 的工程估计，不是硬保证；IO 与 evaluator 成本会带来波动。

## 推荐执行顺序与优先来源

推荐的执行顺序是：**先在 Week11C 同时冻结 A/B 两个规格，但 Week11D 实际执行先跑 R1 replay，再跑 R1b-A；只有在 A 未达到 full gate，或 A 虽然把 FAR 拉下来了但 geometry 指标仍明显异常时，再跑 R1b-B。** 如果 A 已经通过 full gate，那么 B 可以转为论文里的机制对照实验，而不是继续作为 go/no-go 必选项。这个排序的原因很直接：你当前最强的 Week11B 证据是 hard-negative concentration、same-loss overdominance 和 bit collapse；A 比 B 更局部、更轻量、也更不容易因为“保护基线几何”而把 genuine stability 收益重新抹掉。B 应该是第二优先级，因为它更像是“修复已知几何漂移”的手术刀，而不是第一层安全网。这个判断与 high-correlation hashing、Sampling Matters 与 RKD/SPKD 的文献共识相符。citeturn1search14turn14view2turn16view0turn14view6

如果 GPU 资源很充足，也可以并行训练 A 与 B，但建议 **解释上仍然按顺序**：A 是 first-line repair，B 是 second-line repair。无论是否并行，只有当某个 **单独候选** 满足 `GAR ≥ 0.23`、`FAR ≤ 0.023`、`wrong/no-key = 0`、`impostor flip ≥ 0.45`、`effective rank ≥ 24`、`block accept-rate Δ ≤ +0.02` 时，才允许讨论 R2 预注册；否则一律保持 `allow_r2=false`。

优先来源建议按下面这个顺序保留在 Week11C 规格附件中，全部使用原始论文或官方页面：

| 主题 | 首选来源 |
|---|---|
| deep supervised hashing 的 trivial / high-correlation 问题 | AAAI 2018《On Trivial Solution and High Correlation Problems in Deep Supervised Hashing》、NeurIPS 2017《Deep Supervised Discrete Hashing》citeturn1search14turn15view5 |
| binary optimization / Hamming-aware objective | ICCV 2017《HashNet》、CVPR 2018《Deep Cauchy Hashing》、IJCAI 2020《Deep Polarized Network》citeturn14view4turn14view5turn14view1 |
| hard-negative mining / sampling | ICCV 2017《Sampling Matters in Deep Embedding Learning》、CVPR 2018《Deep Adversarial Metric Learning》、ICCV 2017《Focal Loss》citeturn14view2turn14view3turn14view10 |
| relation / geometry preservation | CVPR 2019《Relational Knowledge Distillation》、ICCV 2019《Similarity-Preserving Knowledge Distillation》citeturn16view0turn14view6 |
| anti-collapse / effective-rank diagnostics | NeurIPS 2021《VICReg》、ICML 2021《Barlow Twins》、ICLR 2023《RankMe》citeturn14view11turn20search0turn16view1 |
| biometric hashing 与安全侧警告 | arXiv 2024《BioDeepHash》、Signal Processing 2019《Deep Secure Quantization》、arXiv 2020《Fuzzy Commitments Offer Insufficient Protection…》、JKSU-CIS 2024 pre-image 风险分析、Pattern Recognition 2014 masquerade attackciteturn15view3turn16view4turn15view4turn22view0turn22view1 |
| 多任务 biometric pipeline 的结构提醒 | WACV 2023《A Unified Model for Face Matching and Presentation Attack Detection》citeturn19view0 |
| 评测纪律 | ECCV 2020《A Metric Learning Reality Check》citeturn15view6 |

最终建议可以压缩成一句话：**先用 R1b-A 修“impostor separation + bit diversity”，再视 A 的结果决定是否需要 R1b-B 去修“pairwise geometry”；不要第一轮就把 block-level surrogate、A+B 组合和更复杂模块一起塞进去。**