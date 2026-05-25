# 学习 identity-disjoint 泛化稳定安全二值码的研究报告与 RASH-KOST 方法提案

## Executive Summary

基于你们在 Week9–Week10 的内部实验，当前瓶颈已经非常明确：**首要问题不是 ECC、decoder 或阈值本身，而是未见身份上的 same-finger bit flip 仍然过高，导致 secure-template 层在 FAR 受控时 GAR 无法上去**。Week9–Week12 计划已经把这一点正式写成主技术假设，并把 Week9F 的 identity-disjoint CV holdout `GAR/FAR = 0.2032877604 / 0.0224358974` 设为当前主基线；同时协议上固定了 `DB2 sealed`、`DB1 final diagnostic-only`、候选只用 safe nonfinal identity-disjoint CV holdout 选择。fileciteturn0file0

你随后在会话中汇报的 Week10A/Week10D 结果又把问题进一步收束了：**静态 reliability mask 没有形成主信号或辅助信号，teacher asset gate 也没有通过**。这意味着下一阶段的方法，必须同时满足三件事：第一，不依赖“全局静态 bit mask”作为主要提升手段；第二，不依赖当前不可用的外部 fingerprint-native teacher；第三，不能再走“从头小 CNN 直接学最终码”的路线，而应该**保留当前最可信 A2/Week9F 几何信息，再把 fingerprint-native 先验与可学习二值化真正塞进模型内部**。

从文献看，几条线索高度一致。BioDeepHash 的核心启发是：**先把同一用户的不同采样映射到稳定码，再做密码学级哈希，而不是先得到不稳定码再靠 ECC 硬救**；它明确把“避免 ECC/helper-data 风险”与“学习 stable code”绑定在一起。fileciteturn0file10 CFVNet 的启发则是：**保护层不该只是模型外后处理，而应与 localization、compression、transformation 一起进入端到端训练闭环**。fileciteturn0file8 DeepPrint、FingerNet、IFViT、FDD/FLARE 则共同说明：**单指纹如果想学到固定长度、可保护、跨模态/跨质量更稳的表示，必须显式引入 alignment、orientation、quality、dense/local correspondence 这些 fingerprint-native 先验**。citeturn0search0turn0search1turn0search2turn2search0turn2search1

同样关键的是“该借什么、不该借什么”。IoM hashing 的 index-of-max / ranking 思路确实提供了**对幅值变化不敏感、近似 scale-invariant** 的启发，但它作为**最终模板**在 stolen-token / linkability 场景下已有系统性安全分析，不能直接照搬。fileciteturn0file3 fileciteturn0file7 与此同时，针对深度生物模板直接套 fuzzy commitment/secure sketch 的路线，在熵不足与 helper leakage 方面存在清晰警告，因此不宜再把“更重的 ECC/helper”当作一线突破口。fileciteturn0file6

基于上述内部证据与文献整合，我建议的方法是 **RASH-KOST**：**Ridge-Aligned Stable Hashing for KOST-Compatible Secure Templates**。它不是再换一个 decoder，也不是再塞一个线性 head，而是把你们要的“把二值化过程直接塞进模型”重新定义为一个更完整的系统：**用 fingerprint-native 的 alignment/quality/orientation 前端 + local-global 表征 + 可学习 stable-code head（pre-binary `z` 与 binary `b`）+ ranking-stable 辅助分支 + key-specific transform，去学习一个 identity-disjoint 可泛化的 stable secure binary code**。在实现上，它刻意遵守你们当前边界：**不以外部 teacher 为前提、优先复用 A2/Week9F 强表征、默认兼容当前 KOST secure-template 接口**。

如果把它变成 Week11 的可执行计划，最合理的 ablation 路径就是 R0–R4：`R0=Week9F replay`，`R1=A2-preserve + STE stable-code head`，`R2=R1 + quality-gated masking`，`R3=R2 + ridge/orientation local branch`，`R4=R3 + ranking-stable auxiliary + source-consistency`。建议的成功门槛是：**在 `FAR <= 0.023` 前提下，把 GAR 至少拉到 `> 0.253`，同时保持 `wrong-key = 0`、`no-key = 0`，并让 holdout genuine flip 至少相对下降约 20%**；更强的目标仍然是 `GAR >= 0.30`。如果 R4 仍达不到，则这条技术线应停止并转入 failure-aware paper pack。

## 问题背景与现状

从你们现有结果看，当前问题已经不是“安全模板链条能不能跑通”，而是“**前面的表征与二值化机制，能不能在身份不重叠条件下输出稳定码**”。Week10–Week12 计划已经把整体判断写得很清楚：Week9C 说明 ECC/decoder 不是主瓶颈；Week9F 说明 linear head-only 不能稳健超过 replay；Week9G 说明旧 embedding screen 不够；Week9I 说明扩大 safe pool 后 small CNN 仍然不够；下一阶段的主瓶颈被界定为 **holdout same-finger bit flip remains too high**。fileciteturn0file0

这与原始多模态 deep hashing 文献其实并不冲突。Talreja 等的 deep hashing 框架强调 face+iris 的 feature-level fusion、deep hashing 与 secure sketch integration，但也明确说明它**不是一个可以直接推广到所有生物模态的通用安全框架**。citeturn4academia10 换言之，把多模态 face+iris 的二值化结构直接搬到单指纹，本来就会碰到更强的局部形变、质量波动、姿态差异和 source shift。

进一步看，现有文献并不支持“generic protection 方案普适有效”的想法。Lahmidi 等明确提出：**指纹模板保护更可靠的路线，是针对具体未保护系统定制 specific protection scheme，而不是盲目套 generic solution**。fileciteturn0file4 这恰好解释了为什么你们现在最需要的，不是再找一个新的通用哈希技巧，而是**围绕现有 A2/KOST pipeline 做系统定制**。

把内部负结果翻成设计要求，可以概括成下面这张表。

| 内部结论 | 当前含义 | 对新方法的直接要求 |
|---|---|---|
| Week9C：ECC/decoder 不是主瓶颈 | 后处理救不了不稳定码 | 重点转向表征与可学习二值化 |
| Week9F：trained head 在 identity-disjoint 上不稳 | seen-ID shortcut 明显 | 不用 per-ID codebook；用 pairwise/稳定性目标 |
| Week9I：from-scratch small CNN 失败 | 从头学指纹稳定码不现实 | 保留 A2 强几何，做 A2-preserve |
| Week10A：静态 reliability mask 无信号 | 全局 top-k bit 假设已弱化 | 改成 sample-aware / quality-gated 动态掩码 |
| Week10D：teacher asset gate 未过 | 外部 teacher 目前不可依赖 | 用解析型 fingerprint priors 自给自足 |

文献也给出了更细的结构性启发。Kernel PCA + MLC 的传统路线证明，**从局部/细节描述子出发构造 fixed-length bit-string** 在指纹上本身是可行的，而不是只能从全局 CNN embedding 出发。fileciteturn0file5 DeepPrint 把 alignment 与 minutiae domain knowledge 明确纳入 fixed-length 指纹表征；FingerNet 把 orientation estimation、segmentation、enhancement 与 minutiae extraction 变成统一可学习网络；IFViT 与 FDD/FLARE 则进一步强调**dense local correspondence、pose-based alignment 与 robust enhancement** 对 fixed-length fingerprint representation 的重要性。citeturn0search0turn0search1turn0search2turn2search0turn2search1

问题的另一半来自安全侧。IoM hashing 论文强调 discrete indices、magnitude-independence 与 scale-invariant matching 的优点；但对应的 cryptanalysis 说明，在 stolen-token scenario 下，GRP-IoM 与 URP-IoM 会遭遇严重的 authentication 和 linkability 问题。fileciteturn0file3 fileciteturn0file7 同样，关于 fuzzy commitments 的攻击论文指出，**如果深度模板可用熵不足，那么 helper-data + ECC 组合并不会自动带来强安全，反而可能造成重构与跨系统攻击面**。fileciteturn0file6 BioDeepHash 正是基于这一点，提出“稳定码 + cryptographic hashing”的路线来避免 ECC 带来的额外风险。fileciteturn0file10

因此，现状可以压缩成一句话：**你们现在不是缺一个更强 decoder，而是缺一个能在 identity-disjoint、跨 source、低 FAR 和 key-specific 安全约束下仍稳定的指纹二值码生成机制。**

## 设计目标与约束

新方法的设计目标不应再写成“提升某个 dev 分数”或“优化某个 decoder”，而应写成下面这个约束优化问题：

\[
\min \mathbb{E}\big[d_H(b(x_i^{(1)}), b(x_i^{(2)}))\big]
\]

同时满足：

\[
\mathbb{E}\big[d_H(b(x_i), b(x_j))\big] \approx 0.5,\quad i\neq j
\]

并且在 secure-template 层满足：

\[
\text{GAR@FAR}\le 0.023 \uparrow,\qquad \text{wrong-key GAR}=0,\qquad \text{no-key GAR}=0
\]

这里的核心不是单纯把连续向量 threshold 一次，而是**让 same-finger 的 Hamming 漂移下降，同时把 different-finger 的 bit-level correlation 保持在接近随机的水平**。

你们当前协议中的硬约束必须原样保留：

| 约束项 | 当前要求 |
|---|---|
| 候选选择 | 只能用 safe nonfinal identity-disjoint CV holdout |
| 主指标 | `GAR at FAR <= 0.023` |
| key 安全 | `wrong-key GAR = 0`，并增加 `no-key GAR = 0` |
| DB1 final | 只能 diagnostic-only，不能训练/调参/选模 |
| DB2 | sealed，不访问 |
| 外部资产 | 默认不依赖；只有 gate 通过才引入 |
| 历史结果 | Week8/Week9 旧目录只读，不复写 |
| 声明边界 | 不做 deploy-ready、fresh validation success、formal security proof |

连续空间也不能被忽略。Jiang 等指出，现代深度生物识别系统普遍输出**实值模板**，实际匹配更接近 Euclidean/Cosine 几何，而不是原生 Hamming；因此合理的保护方案需要同时考虑连续空间与受保护空间，而不是只在末端二值域里想办法。fileciteturn0file9 这正是为什么 RASH-KOST 会在 `pre-binary z` 上定义连续损失，再通过可学习二值头导向最终 `b`。

围绕这些约束，设计上应坚持三条原则。第一，**不要重新从零开始学一个全新指纹表示**；当前最可信的几何锚仍是 Week9F/ A2 replay，所以新方法必须显式保留 A2。第二，**不要把 static mask 当主角**；Week10A 已经基本否定“存在一组固定全局稳定 bit 可以直接挑出来”的假设，因此 mask 必须变成 sample-aware、quality-aware 的动态变量。第三，**不要把 IoM 或 full fuzzy commitment 当最终答案**；正确的借法，是借 IoM 的“排序稳定”思想做辅助正则，借 secure sketch 的工程接口做兼容，但最终模板仍应优先落到 key-specific transform + hash-only 或 light-helper 模式上。fileciteturn0file3 fileciteturn0file7 fileciteturn0file6 fileciteturn0file10

## 方法提案 RASH-KOST

我建议的新方法命名为 **RASH-KOST**，全称为 **Ridge-Aligned Stable Hashing for KOST-Compatible Secure Templates**。这里的重点有三层：`Ridge-Aligned` 表示前端显式引入 ridge / orientation / quality 先验；`Stable Hashing` 表示训练目标是 identity-disjoint stable code；`KOST-Compatible` 表示输出接口兼容现有 secure-template 链路，而不是另起炉灶。

从思想上看，RASH-KOST 把 BioDeepHash、CFVNet、FingerNet、DeepPrint、IFViT/FDD/FLARE 这几类文献做了一个针对你们场景的交叉重组：BioDeepHash 提供“先学稳定码再做密码学处理”的大方向；CFVNet 提供“保护层要塞进模型内部”的系统观；FingerNet 与 DeepPrint 提供 alignment / orientation / minutiae-oriented 先验；IFViT 与 FDD/FLARE 提供 dense/local fingerprint representation 的局部-全局融合思路。fileciteturn0file10 fileciteturn0file8 citeturn0search1turn0search0turn0search2turn2search0turn2search1

```mermaid
flowchart LR
    X["输入指纹图像 x"] --> F["前端代理<br/>前景 / ROI / 方向场 / 质量 / 细节点 proxy"]
    F --> A["对齐后的 ROI"]
    F --> T["质量与方向 token"]
    A --> G["Global branch"]
    A --> L["Local ridge branch"]
    T --> L
    G --> H["local-global 融合表征 h"]
    L --> H
    H --> Z["stable-code head<br/>pre-binary z"]
    Z --> B["STE binary head<br/>binary b"]
    Z --> R["ranking-stable auxiliary branch"]
    F --> M["quality-gated mask m"]
    B --> K["key-specific transform T_k"]
    M --> K
    K --> O["secure-template output<br/>hash-only 或 lite-helper"]
    X --> A2["frozen A2 anchor a"]
    A2 -. "A2-preserve" .-> Z
    R -. "ranking loss" .-> Z
    M -. "mask-weighted losses" .-> Z
```

**前端 alignment / quality / orientation 模块** 不应再依赖外部 teacher 作为前提，因为 Week10D 已经说明这条门还没开。最低可行实现是**解析型 fingerprint priors 自给自足**：用前景分割、ROI 归一化、structure tensor / gradient 或 STFT/Gabor 类方法得到 orientation field、coherence 与 local ridge quality，再加上简单 skeleton / crossing-number 得到弱 minutiae proxy。FingerNet 的价值在于说明 orientation、segmentation、enhancement、minutiae extraction 完全可以被“卷积化”为可学习网络；但在你们当前阶段，更现实的做法是先用**可实现的解析前端 + 极轻量 learnable refinement**，而不是等待 teacher asset gate 通过。citeturn0search1turn5search1turn5search16

**local-global representation 模块** 的目标不是取代 A2，而是补齐 A2 当前最缺的 fingerprint-native 结构信息。Global branch 负责保留与 A2 类似的整体判别几何；Local ridge branch 则针对高质量 ridge 区域抽取局部 token，吸收 orientation、quality 与 minutiae proxy。这里的设计明显更像 DeepPrint、IFViT、FDD/FLARE 的混合体：DeepPrint 表明 fixed-length fingerprint representation 可以同时吸收 alignment 与 minutiae knowledge；IFViT 和 FDD/FLARE 表明局部密集表征、姿态对齐和 robust enhancement 对固定长度指纹表示很关键。citeturn0search0turn0search2turn2search0turn2search1

**stable-code head** 是方法的核心。它输出 `pre-binary z` 与最终 `binary b`。建议默认让最终码长 `B=768`，以兼容你们现有 secure-template/KOST 接口；若内部 hidden 宽度需要更大，可在 head 内部加入更宽瓶颈，但其确切宽度**未指定**。这里不建议采用“给每个训练身份预分配一个固定哈希中心/目标码”的方法，因为这种 seen-ID codebook 和你们 Week9D/9F 的失败模式高度相似；更合理的是用**pairwise same-finger stability + impostor decorrelation + A2-preserve** 去学一种可迁移的稳定机制，而不是学一个训练身份查表器。BioDeepHash 对“预定义 template/codes”路线也提出过 revocability 与实际部署上的问题。fileciteturn0file10

**ranking-stable auxiliary branch** 是这个方法里最有“新启发”但同时最需要克制的部分。IoM hashing 的价值，不在于把 index-of-max 最终存下来，而在于它提醒我们：**同一指纹在不同采样下，幅值会漂，但相对排序可能更稳**。因此，RASH-KOST 只把 IoM/排序思想用作**辅助一致性正则**：把 `z` 分组后，要求 same-finger 的组内 soft-rank / top-1 分布保持一致，从而提升对亮度、对比度、轻度质量波动的鲁棒性；但最终模板仍然来自 `STE binary head` 的 `b`，而不是 IoM discrete indices。这样既借到了排序稳定性，又避开了 IoM 作为最终模板时在 stolen-token/linkability 下的已知风险。fileciteturn0file3 fileciteturn0file7

**key-specific transform 与 secure-template 输出** 采取“双轨制”。在更强稳定码尚未被证明之前，不宜把 full fuzzy commitment 当默认目标。更合理的是：先得到稳定 `b`，再经过 application-specific binary string、keyed permutation / masking 等 `T_k` 进入两种输出模式。第一种是 **hash-only mode**，即对 key-conditioned code 做 salted hash，最少泄漏；第二种是 **lite-helper mode**，即仅在恢复容错仍不足时，才保留最小化 helper metadata，并强制进入 Week12 leakage-lite 审计。BioDeepHash 的核心论点支持前者；fuzzy commitment 攻击文献提醒我们后者必须非常克制。fileciteturn0file10 fileciteturn0file6

围绕二值头，推荐的备选设计对比如下。这个比较综合了 IoM hashing、其 cryptanalysis、STE 文献以及 deep hashing 中的量化/极化思路。fileciteturn0file3 fileciteturn0file7 citeturn0search3turn3search9

| 方案 | 优点 | 主要问题 | 与当前内部结论的匹配度 | 结论 |
|---|---|---|---|---|
| sign-threshold 后处理 | 最简单、零训练 | 不可学习，无法直接优化 same-finger stability | 低；已基本被历史实验覆盖 | 不推荐作为主线 |
| IoM 作为最终模板 | 幅值不敏感、排序稳定 | stolen-token / linkability 风险明确 | 低；安全侧风险太高 | 不推荐 |
| 纯 STE binary head | 可端到端训练，兼容现有 768-bit 流程 | 若无量化约束，容易近零摇摆 | 中 | 可作 R1 起点 |
| STE + polarization / quantization | 减少 near-zero bit，便于稳定码形成 | 若过强会损伤判别性 | 高 | 建议纳入默认配置 |
| **STE + ranking auxiliary** | 兼顾可学习二值化与排序稳健性 | 设计更复杂，需防止 auxiliary collapse | **最高** | **推荐作为最终主线** |

关于最终输出模式，结合你们当前 secure-template 方向与文献中的安全提醒，建议这样取舍。fileciteturn0file10 fileciteturn0file6

| 输出模式 | 数据库存储内容 | 适用场景 | 主要风险 | 当前建议 |
|---|---|---|---|---|
| hash-only | `SHA-256(T_k(b) || salt || app_id)` | 当 holdout flip 已显著下降，码足够稳 | 容错最弱 | 最优终局模式 |
| lite-helper | 哈希 + 受控最小 helper / bit-confidence metadata | 过渡阶段，仍需少量容错 | helper leakage、linkability | 可作为 Week11→Week12 过渡 |
| full fuzzy commitment / heavy helper | 大量 helper + ECC | 只在稳定码极差时“看似有救” | 熵不足、可解码攻击面、重构风险 | 当前不宜作为主线 |

## 损失函数与数据需求

为了让 `z` 和 `b` 真正对应“identity-disjoint 稳定安全二值码”，训练目标必须同时约束**同指纹稳定、异指去相关、码平衡、源域一致、量化间隔、动态质量门控，以及 A2 几何保真**。这正是 RASH-KOST 与“只在末端做阈值化”的根本区别。

设模型对输入 `x` 输出 `z=f_\theta(x)\in \mathbb{R}^{B}`，训练时用

\[
\hat b = \tanh(\alpha z)\in (-1,1)^B
\]

作为软二值近似，推理时用

\[
b = \operatorname{sign}(z)\in\{-1,+1\}^B
\]

并采用 straight-through estimator：

\[
\frac{\partial \mathcal{L}}{\partial z_k}\approx \frac{\partial \mathcal{L}}{\partial b_k}\mathbf{1}(|z_k|\le 1)
\]

这种处理直接继承了 Bengio 等关于非光滑/随机二值单元梯度近似的思路。citeturn0search3

设前端与 local branch 还产生 bit-level 质量门控向量 \(m(x)\in[0,1]^B\)，有效软码记为

\[
\bar b = m \odot \hat b
\]

对任意一对样本 \((p,q)\)，定义质量加权相关性：

\[
c_{pq}=\frac{\sum_{k=1}^{B} m_{p,k}m_{q,k}\hat b_{p,k}\hat b_{q,k}}{\sum_{k=1}^{B} m_{p,k}m_{q,k}+\varepsilon}
\]

以及 soft Hamming：

\[
h_{pq}=\frac{1-c_{pq}}{2}
\]

**同指纹稳定损失** 用于直接压低 holdout genuine flip：

\[
\mathcal{L}_{same}=\mathbb{E}_{(p,q)\in \mathcal{P}}\left[h_{pq}\right]
\]

其中 \(\mathcal{P}\) 是 same-finger pair 集合。这个损失不是 generic metric learning，而是**显式朝“bit 级一致”优化**。

**异指去相关损失** 不把目标设成“越远越好”，而是更贴近 secure binary code 需求：不同手指的 bit 相关性应接近随机，即 \(c_{pq}\approx 0\)：

\[
\mathcal{L}_{imp}=\mathbb{E}_{(p,q)\in \mathcal{N}}\left[\max\left(0, |c_{pq}|-\epsilon_{imp}\right)^2\right]
\]

其中 \(\mathcal{N}\) 为 impostor pairs。这样设计的好处是：它直指你们想要的 `impostor flip ≈ 0.5`，而不只是拉大某个连续距离。

**比特平衡 / 熵提升损失** 用来防止所有位塌缩到全 1 或全 -1。记 batch 内第 \(k\) 位的均值为

\[
\mu_k=\frac{1}{N}\sum_{n=1}^{N}\hat b_{n,k}
\]

则平衡项写为

\[
\mathcal{L}_{bal}=\frac1B\sum_{k=1}^{B}\mu_k^2
\]

若进一步考虑位间独立性，可定义

\[
C=\frac1N\hat B^\top \hat B,\qquad
\mathcal{L}_{decor}=\frac{1}{B(B-1)}\sum_{u\neq v} C_{uv}^2
\]

总的熵/平衡项为

\[
\mathcal{L}_{ent}=\mathcal{L}_{bal}+\lambda_{decor}\mathcal{L}_{decor}
\]

这类思想与 deep hashing 中“平衡 + 去相关”的基本要求一致。DPSH 强调了 pairwise supervision 下同时学习特征与哈希码的重要性；DCH 强调了让同类样本落入小 Hamming ball 的集中化目标；DPN 则直接提出把输出推离 0 的 polarization 思路。citeturn1search1turn3search16turn3search9

**源域一致性损失** 用于 current / DB1 的边际对齐。由于你们的 source 间身份本来就是 disjoint 的，所以这里不应做 class-conditional alignment，而应做**边际分布不可分 + bit 统计对齐**。建议采用 DANN 风格对抗项：

\[
\mathcal{L}_{src-adv}=
\mathbb{E}\left[\operatorname{CE}(D_\phi(\operatorname{GRL}(h)), d)\right]
\]

其中 \(d\in\{\text{current}, \text{DB1}\}\)。为了防止对抗项只在连续空间有效、到了 bit 域仍漂，可以再加一个 per-bit mean alignment：

\[
\mathcal{L}_{src-bit}=
\left\|\mu^{current}-\mu^{DB1}\right\|_2^2
\]

最终

\[
\mathcal{L}_{src}=\mathcal{L}_{src-adv}+\beta \mathcal{L}_{src-bit}
\]

DANN 的原始动机正是学到“对域不可分、对主任务可分”的表征。citeturn1search0

**量化 / STE 极化损失** 用于压制 near-zero logits，减少 bit 摇摆。一个简单可行的极化项是：

\[
\mathcal{L}_{q}=
\frac1{NB}\sum_{n,k}\max(0,\delta-|z_{n,k}|)^2
\]

也可以理解为“把每一位都推离 0 的量化间隔损失”。这与 DPN 的 polarization loss 思路是一致的。citeturn3search9

**质量门控掩码损失** 不再把 mask 当全局固定 top-k，而是让 same-finger 的有效位分布趋同，同时约束掩码密度别过稀或过密：

\[
\mathcal{L}_{mask}=
\mathbb{E}_{(p,q)\in\mathcal{P}}\left[\|m_p-m_q\|_1\right]
+ \gamma\left(\bar m-\rho\right)^2
\]

其中 \(\bar m=\frac1{NB}\sum_{n,k}m_{n,k}\)，\(\rho\) 为目标保留率。这个项的意义在于：**Week10A 已经基本否定“固定 global mask”假设，而 sample-aware quality-gated mask 仍然是未被证伪的方向**。

**A2-preserve 项** 直接把当前最可信的 A2 几何作为锚。设当前样本对应的 frozen A2 embedding 为 \(a_n^{A2}\)，则可以写成简单的余弦蒸馏：

\[
\mathcal{L}_{A2}=
\mathbb{E}_{n}\left[1-\cos(W_a h_n,\ a_n^{A2})\right]
\]

若你们希望更强的几何保留，也可以加邻域保形项；但最低可行版本只需样本级蒸馏即可。

**ranking-stable 辅助损失** 是 RASH-KOST 的差异化重点。把 `z` 划分成 \(G\) 组，每组长度 \(M\)，记第 \(g\) 组的 soft rank 分布为

\[
p^{(g)} = \operatorname{softmax}(z^{(g)}/\tau)
\]

对于 same-finger pair，要求组内排序分布一致：

\[
\mathcal{L}_{rank}=
\mathbb{E}_{(p,q)\in\mathcal{P}}
\left[\sum_{g=1}^{G}\operatorname{JS}\left(p_p^{(g)}\ \|\ p_q^{(g)}\right)\right]
\]

这个损失的关键不是把 argmax index 存下来，而是用组内排序稳定性去辅助学习 `z` 的幅值无关鲁棒性。**最终模板仍然是 `b=sign(z)`，而不是 IoM code**。

因此，推荐的总损失是：

\[
\mathcal{L}=
\lambda_s\mathcal{L}_{same}
+\lambda_i\mathcal{L}_{imp}
+\lambda_e\mathcal{L}_{ent}
+\lambda_{src}\mathcal{L}_{src}
+\lambda_q\mathcal{L}_{q}
+\lambda_m\mathcal{L}_{mask}
+\lambda_a\mathcal{L}_{A2}
+\lambda_r\mathcal{L}_{rank}
\]

如训练初期不稳，可以附加一个**可选**的判别锚项 \(\mathcal{L}_{id}^{opt}\)（例如 supervised contrastive），但它不应主导训练方向，否则很容易重新滑回 seen-identity shortcut。

在数据与预处理上，当前最低可行配置应当完全服从你们既有 protocol：Week9H safe pool 总计 85 个 safe nonfinal identities、1680 行数据可用于 train/CV；DB1 final 的 40 identities / 320 行只做 diagnostic；DB2 继续 sealed。fileciteturn0file0 前端 quality map 若不引入额外依赖，最低可行版本就用**local contrast + ridge coherence + foreground mask + orientation certainty**；若资产许可允许，可额外接入 NFIQ 2 的全局质量值作为统计变量，因为 NFIQ 2 的设计目标就是把指纹图像质量与 operational recognition performance 对齐。citeturn5search1turn5search16

建议的数据准备如下：

| 组件 | 最低可行实现 | 可选增强 | 当前状态 |
|---|---|---|---|
| ROI / alignment | 解析型 ROI 归一化 + 轻量可学习 refinement | STN / DeepPrint-style alignment | 可立即做 |
| orientation field | structure tensor / gradient / Gabor/STFT proxy | FingerNet-style learnable refinement | 可立即做 |
| quality map | coherence + local contrast + foreground + blur proxy | NFIQ 2 全局质量、learned quality head | 全局值资产未指定 |
| minutiae proxy | skeleton + crossing-number + singularity proxy | FingerNet/外部 teacher heatmap | teacher gate 当前未过 |
| A2 anchor | 现有 frozen A2 embedding export | 邻域关系保形蒸馏 | 可立即做 |

增强策略也应当围绕 fingerprint physics，而不是通用视觉增广。推荐只使用**小角度旋转、微平移、轻度弹性/TPS、gamma/对比度、局部 blur/noise、patch dropout**，避免水平翻转与大形变，因为后者会改变 ridge topology。由于 modern deep biometrics 往往首先工作在实值模板与 Euclidean/Cosine 几何上，连续空间增广与连续空间损失一定要先于最终 sign 进行。fileciteturn0file9

有些实现细节目前**未指定**，这里给出最低可行默认值，便于真正进入 Week11：

| 项目 | 建议值 / 备注 |
|---|---|
| 最终 binary bits `B` | **768 推荐**，与现有 KOST 接口兼容 |
| stable head 内部隐藏宽度 | 未指定；若需要更高容量，可用 1024 hidden |
| differentiable ranking operator | 未指定；建议先用 groupwise softmax-top1 近似 |
| optimizer | 未指定；建议 AdamW |
| batch size | 未指定；建议 pair-balanced、含跨源 hard negatives |
| fold 数 | **5 folds**，与当前 CV 习惯保持一致 |
| secure sketch family | 未指定；默认沿用当前 KOST infra |
| 优先评估的 security bits | **32 位优先**；48 位作次级扫描 |

## 实验协议与安全审计

RASH-KOST 最适合按 **Week11-style R0–R4** 做渐进式 ablation，而不是一口气训练 full model。这样既能对齐你们当前基线，也能把每个模块的作用单独量化。

| Run | 配置 | 要回答的问题 |
|---|---|---|
| **R0** | Week9F replay，不训练 | 当前真实主基线是否复现 |
| **R1** | A2-preserve + global branch + STE stable-code head + `L_same/L_imp/L_ent/L_q` | “可学习二值化”本身是否超过 replay |
| **R2** | R1 + quality-gated mask + `L_mask` | sample-aware reliability 是否优于静态 mask |
| **R3** | R2 + local ridge branch + alignment/orientation/quality front-end | fingerprint-native priors 是否真正带来泛化收益 |
| **R4** | R3 + ranking-stable auxiliary + source-consistency | 完整 RASH-KOST-lite 是否在 identity-disjoint 上形成主信号 |

在 protocol 上，建议严格执行以下顺序。每一 fold 的训练身份内部再划出 train/calibration 子部分；**训练、阈值、温度、早停** 全部只用 fold 内 train/calibration 完成；holdout identities 只在训练结束后评估一次，用于该 run 的 fold 分数汇总；**DB1 final 只能在整个 run/超参冻结之后做 diagnostic-only replay**，不许反向改模型。这样才能避免再次把 diagnostic 集偷用成选择集。

主评估指标建议固定如下：

| 指标 | 含义 | 选择角色 |
|---|---|---|
| `CV holdout GAR @ FAR <= 0.023` | 主 secure-template 选择指标 | **主指标** |
| holdout genuine flip | same-finger bit 稳定性 | **主诊断** |
| holdout impostor flip | different-finger 是否近随机 | **主诊断** |
| wrong-key GAR | 错 key 是否仍被接受 | **安全硬门** |
| no-key GAR | 无 key / 默认 key 是否仍被接受 | **安全硬门** |
| fold mean ± std | split 稳定性 | **可靠性门槛** |
| worst-fold GAR/FAR | 是否有 catastrophic fold | **冻结前检查** |
| DB1 final diagnostic GAR/FAR | 只做泛化诊断 | **不可用于选择** |
| helper-only linkability AUC | helper/metadata 是否可单独链接身份 | **Week12 核查** |
| cross-key template/helper correlation | 跨应用可链接性 | **Week12 核查** |
| stolen-token attack proxy | attacker 已知 key 时能否链接/冒充 | **Week12 核查** |

当前成功门槛建议仍然沿用你们已讨论过的 guardrail：首先要求 `wrong-key GAR = 0`、`no-key GAR = 0`；在此基础上，**主门槛** 是

\[
GAR @ FAR\le 0.023 > 0.253
\]

这相当于相对 Week9F 主基线获得至少 `+0.05` 的绝对提升。**更强门槛** 依旧是

\[
GAR @ FAR\le 0.023 \ge 0.30
\]

同时还应要求 holdout genuine flip 有明显下降，推荐把**相对下降约 20%** 作为 Week11 晋级 Week12 的经验门槛。仍未指定的部分，应在 Week10E 预注册时写清：如 `σ_GAR` 的容忍范围、worst-fold collapse 的定量阈值等。

由于 secure-template 输出模式可能需要两阶段推进，建议在实验中同时对 `hash-only` 与 `lite-helper` 两种模式跑审计，但把选择逻辑分开。`hash-only` 更安全，适合真正 freeze 候选；`lite-helper` 仅作过渡，只要它入围，Week12 都必须补做 leakage-lite。围绕 output 层的建议如下：

| 输出评估模式 | Week11 是否必须跑 | 进入 Week12 的条件 |
|---|---|---|
| hash-only | 是 | 若 GAR/FAR 已满足门槛，优先直接进入 Week12 |
| lite-helper | 是 | 仅当 helper leakage AUC、cross-key corr 过关时可继续 |
| heavy helper / full fuzzy commitment | 否 | 不建议作为主线候选 |

安全审计部分不应只停留在 wrong-key。至少要做四类测试。第一类是 **wrong-key / no-key tests**：同一 finger、错误 key 或空 key 时，GAR 必须接近 0。第二类是 **helper leakage proxies**：只用 helper / metadata 判断“是否同一人”，AUC 应尽量接近 0.5，推荐 `<=0.55`；若高于 `0.60`，应视为红线。第三类是 **cross-key / cross-application linkability**：同一人不同 key 下的 protected records，不能显著比随机对更相似。第四类是 **stolen-token / record-multiplicity proxy**：假设攻击者拿到 key 与多份受保护记录，观察候选空间压缩、链接成功率或 impostor acceptance 是否异常上升。IoM cryptanalysis 与 fuzzy commitment 攻击论文都表明：如果这些审计不做，仅凭“表面不可逆”是不够的。fileciteturn0file7 fileciteturn0file6

## 风险、失败模式与里程碑

RASH-KOST 的优势在于它把你们当前最关键的几个负结果，全都转成了可执行设计；但它同样有明确风险，而且这些风险应该在实验前就被写进 stop/go 规则。

| 失败现象 | 高概率原因 | 首选修正 |
|---|---|---|
| GAR 几乎不涨，genuine flip 也不降 | front-end priors 太弱，stable head 仍在学身份 shortcut | 增强 local branch；提高 anchor-based same-finger pair 采样；加强 A2-preserve |
| GAR 上升但 FAR 明显超 0.023 | `L_imp` 或 `L_src` 不足；负样本挖掘不够 | 提高 cross-source hard-negative 比例；加大去相关约束 |
| genuine flip 下降但 wrong-key > 0 | key transform 太弱或接口实现有漏洞 | 强化 keyed permutation/app string；加入 key-separation negative test |
| CV 好但 DB1 diagnostic FAR 爆炸 | source drift 仍重，domain shortcut 未去掉 | 调强 `L_src`；减少 source-specific augmentation 伪信号 |
| helper-only AUC 偏高 | dynamic mask/helper metadata 泄漏过多 | 回退到 hash-only；减少存储的 reliability metadata |
| fold variance 很大 | 方法依赖 lucky split；数据量不足 | 收紧模型容量；增加 A2-preserve 权重；必要时停止 freeze |

需要特别强调的一个风险，是 **dynamic mask 本身可能变成泄漏源**。也就是说，Week10A 证伪的是“固定全局 mask”，但并不自动说明“存储动态 mask 一定安全”。因此，RASH-KOST 最稳妥的默认做法应当是：**先让 mask 主要活在训练损失和 on-the-fly verification weighting 里，而不是默认作为数据库字段存储**；只有当 Week11 证明必须保留少量 reliability metadata 才能达到门槛，才进入 lite-helper 模式，并在 Week12 强制做 leakage-lite 审计。

另一个风险是 **source-consistency 可能过强**。如果 Week10C 最后发现 source AUC 并没有明显很高，那么过强的 domain adversarial 反而会洗掉 identity 信息。因此，`L_src` 的权重最好由 Week10C 结果来调：若 domain drift `actionable=true`，则 R4 强开；若否，则只保留弱边际对齐项，不做强 adversarial。

里程碑上，我建议把这条线分为三段，而且每一段都要有明确“继续/停止”条件。

| 阶段 | 目标 | 输出 | 停止条件 |
|---|---|---|---|
| **Week10E spec** | 不训练，只验证 proxy 前端、A2 接口、quality/flip 相关性 | spec、proxy 可用性、corr 分析、损失注册 | 若 quality 与 flip 毫无关联，削弱/删除 mask 分支 |
| **Week11 R0–R4** | 训练并比较模块收益 | ablation 表、CV holdout 指标、fold variance | 若 R4 仍不超 `0.253@0.023` 且 flip 不降，停止技术线 |
| **Week12 leakage-lite** | 对候选做 helper/linkability/stolen-token 审计 | leakage-lite 报告、freeze/no-freeze 决策 | 若 helper AUC、cross-key corr 或 wrong-key 不过线，拒绝 freeze |

如果 Week10B calibration scan 后续出现正信号，它应当作为 **R4 之后的后处理组件**，而不是替代 RASH-KOST 的训练主线；如果 Week10C 发现 false accepts 强烈集中在某类 cross-source hard negatives，那么 Week11 的 hard-negative sampler 应显式偏向这些簇。也就是说，Week10B/C 不是和 RASH-KOST 冲突，而是应该作为 `R4` 的偏置来源。

最终的 go/no-go 规则可以写得非常清楚：**若 RASH-KOST-lite 在 Week11 仍无法超过 Week9F 基线至少 0.05 的绝对 GAR，且 holdout flip 没有实质下降，则说明“可泛化稳定安全二值码”这一步在当前数据/协议下仍未被打通，应停止工程推进，转入 failure-aware paper pack。**

## 关键参考比较

下表只列与 RASH-KOST 直接相关、且最值得优先读或优先引用的参考。它们分成三类：你已提供的核心文献、可直接支撑单指纹表征的新原始论文、以及对损失设计有直接帮助的方法论文。

| 参考 | 主要贡献 | 对 RASH-KOST 的直接借鉴 | 适用性 | 关键注意点 |
|---|---|---|---|---|
| Deep Hashing for Secure Multimodal Biometrics citeturn4academia10 | 把 multimodal fusion、deep hashing 与 secure sketch 结合 | 作为“深哈希 + 安全模板”的概念起点 | 中 | 作者自己明确说**不是通用到所有模态** |
| BioDeepHash fileciteturn0file10 | stable code + cryptographic hashing，强调避免 ECC/helper 风险 | 提供“先学稳定码、再做强哈希”的主思路 | **高** | 数据在 face/iris，不是单指纹 |
| CFVNet fileciteturn0file8 | localization / compression / transformation 与识别的端到端一体化 | 说明保护层应进入模型内部 | 高 | 模态是 finger vein，不是 fingerprint |
| FingerNet citeturn0search1 | orientation、segmentation、enhancement、minutiae 统一网络化 | 前端代理与轻量 refinement 的直接来源 | **高** | 主要目标是 minutiae extraction |
| DeepPrint citeturn0search0 | fixed-length（200 bytes）指纹表示，纳入 alignment 与 minutiae knowledge | global branch 与 fixed-length 表征的直接来源 | **高** | 不是安全模板论文 |
| IFViT citeturn0search2 | interpretable fixed-length fingerprint ViT，强调 dense points | local branch / interpretability 的直接来源 | 高 | 模型可能偏重、需 lite 化 |
| FDD / FLARE citeturn2search0turn2search1 | dense descriptor + alignment + robust enhancement | 局部稠密 token 与 local-global 融合的来源 | **高** | 偏 matching，不直接给安全层 |
| IoM hashing fileciteturn0file3 | index-of-max，强调 magnitude-independence、scale invariance | ranking-stable auxiliary 的灵感来源 | 中 | 不宜直接做最终模板 |
| IoM cryptanalysis fileciteturn0file7 | 指出 IoM 在 stolen-token/linkability 下的严重问题 | 给出“只借思想、不借最终模板”的安全边界 | **高** | 是风险论文，不是可用方案 |
| Fuzzy Commitments Offer Insufficient Protection… fileciteturn0file6 | 指出深模板熵不足时 fuzzy commitment/helper 可能失效 | 支持 hash-only / lite-helper 优先级 | **高** | 模态是 face，但警告对深模板普遍重要 |
| On the methodology of fingerprint template protection reliability fileciteturn0file4 | 主张系统特定 protection scheme 优于 generic solution | 支持“围绕现有 A2/KOST 系统定制方案” | **高** | 更偏 methodology，不给深学习细节 |
| Kernel PCA bit-string cancellable fingerprint template fileciteturn0file5 | 从 minutiae/local descriptor 到 fixed-length bit-string | 证明“局部描述子→固定长度二值码”可行 | 中高 | 传统路线，泛化能力与深表征不同 |
| Cancelable biometric schemes for Euclidean and Cosine metric fileciteturn0file9 | 强调现代深模板是实值、匹配多依赖 Euclidean/Cosine | 支持在 `z` 上做连续空间损失 | 高 | 不是指纹专用论文 |
| Domain-Adversarial Training of Neural Networks citeturn1search0 | 学习域不可分但任务可分的表征 | `L_src` 的核心依据 | 中高 | 需防止域对抗过强 |
| Bengio STE / hard neuron gradient citeturn0search3 | 为不可微二值单元提供训练近似 | `STE binary head` 的直接训练依据 | **高** | 只是训练技巧，不解决稳定性本身 |
| Deep Polarized Network citeturn3search9 | 用 polarization loss 把输出推离 0 | `L_q` 的直接动机 | 高 | 来自通用 hashing，不是 biometric 专文 |

综合这些参考与当前内部证据，最合理的新路线并不是“再找一个新哈希函数”，而是：**在不依赖外部 teacher、不过度依赖 ECC/helper、不丢掉 A2 强几何的前提下，学习一个带 fingerprint-native 先验、可在 identity-disjoint 条件下泛化的 stable secure binary code。RASH-KOST 正是为此而设计。**