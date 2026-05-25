# 在当前 R1/R1b 头侧二值化与 protected-domain 解码不一致背景下的可行方法研究报告

## 执行摘要

你现在遇到的，不是“再把 head 训久一点”就能自然消失的小问题，而是一个**目标函数错位**问题：头侧训练主要在优化全局连续空间或全局二值相似度，而真正上线时决定 FAR 的却是 **protected-domain 的块级通过逻辑、擦除规则、以及 all-block-pass 接受准则**。Week11E 已把病灶指向了 chunk-level collapse、broad block shift、pre-key hard-pool miss、pairwise geometry drift 等层面；而 Week11G/现有计划又明确没有启用 block-level surrogate、chunk loss、protected-domain hard sampler，所以“几何变好但 FAR 仍高”其实是高度一致的结果。fileciteturn0file2 fileciteturn0file0

这类问题**不是无解**，但最合理的修法不是继续沿“纯 head-side 全局距离/几何保持”方向微调，而是把训练目标改成**受保护域可微代理 + 低 FPR 直接优化 + train-fold-only 的 masked hard mining**。从近五年的论文看，最值得优先组合的路线不是某一篇“银弹论文”，而是三类方法叠加：第一类是**可微二值化/哈希**方法，用来控制 near-zero bits、bit correlation、中心间距和局部一致性；第二类是**低 FPR 直接优化**方法，用来真正盯住 FAR 尾部；第三类是**decoder-aware/erasure-aware surrogate**，用软块通过率或神经解码器 surrogate 把训练目标对齐到 protected-domain 接受事件本身。citeturn10search2turn24view17turn25view3turn25view4turn24view10turn24view13

我给出的结论是：**最优先短期方案**应当是  
**方案 A：Soft All-Pass Decoder Surrogate + pAUC/TPR@FPR + Masked XBM Hard Mining + 轻量 RKD**；  
**次优先短期方案**应当是  
**方案 B：Chunk-CVaR Margin + Masked Circle/XBM + DPN/OrthoHash 辅助正则**。  
如果这两条固定 decoder 的路线仍不能拿到 mechanism-positive，那么再上 **ECCT-lite / GNBP surrogate**；再往后才是 **joint code/decoder co-design**。这是因为 template protection 研究反复提醒：识别率之外，系统还必须兼顾不可逆、可撤销、不可关联，以及严格的无泄漏评估协议；而在 BTP 场景里，单纯“保相似的哈希”并不自动等于安全。citeturn24view14turn24view15turn26view2turn26view3

## 问题重述与设计原则

你当前的 protected-domain 机制，本质上不是“全局 Hamming 距离阈值判别”，而是一个**块级、擦除感知、需要整体通过**的判定器；所以只要少数逻辑块在训练里没有被正确约束，就可能出现“全局 rank/corr 看起来还行，但 decoder accept 整体上移”的现象。Week11E 的审计文件已经定位到这一点：它不是 quota 实现错误，而是 hard pool、margin/loss force、局部 bit 稳定性与 block score shift 的综合失配。fileciteturn0file3 fileciteturn0file2

这和中文二值网络综述里反复讨论的一个核心困难是同源的：**前向二值化与反向梯度近似不一致**，这会让训练时“看起来可学”的连续量，在真正 sign / threshold / erasure 后表现出完全不同的误差结构。中文深度哈希综述也表明，很多深度哈希方法优化的是全局语义保持、中心相似度或局部 pair/triplet 关系，但并没有把“块级容错解码是否通过”作为原生目标。citeturn10search2turn24view17turn24view0turn24view1

同时，BTP 领域近年的综述给了两个重要约束：  
其一，深度学习不应只用于 feature extractor，也可以进入 feature transformation、alignment、template construction 等保护环节；  
其二，评估不能只看 GAR/FAR，还要考虑 irreversibility、revocability、unlinkability，以及实验可复现与协议无泄漏。citeturn24view14turn24view15turn10search3turn26view2  
再结合针对 LSH-based BTP 的安全分析，可以明确一点：**“保局部相似”、“汉明空间可分”并不天然安全**，如果只顾识别性能而不审计受保护模板结构，可能留下重建和关联风险。citeturn26view3

所以，后续所有方法筛选必须服从四条设计原则。  
第一，**训练分数必须尽量接近 protected-domain 接受事件**，而不是继续把 raw cosine / raw soft-Hamming 当成唯一监督。citeturn24view10turn24view13  
第二，**优化目标必须直指低 FPR 尾部**，因为你现在的核心损失是 FAR 爆炸，而不是平均检索指标不够高。citeturn25view2turn25view3turn25view4  
第三，**hard mining 必须在 train-fold only 的 masked / pseudo-erasure 域里做**，不能再用 pre-key 距离代替 protected-domain 风险。这个结论和你自己的审计结果是一致的。fileciteturn0file2  
第四，**评估协议必须保持 identity-disjoint、dev-only 选型、strict no-leakage**。近年的 face train/test overlap 研究表明，身份重叠会显著夸大测试表现，尤其在困难测试集上更严重。citeturn26view0

如果先读中文资料，我建议首读顺序是：《深度哈希图像检索方法综述》、 《二值卷积神经网络综述》、 《生物特征识别模板保护综述》。前两篇对应“为什么全局哈希/STE 不等于受保护域可解码”，最后一篇负责把系统重新放回 BTP 安全框架中。citeturn24view17turn10search2turn10search3

```mermaid
flowchart LR
    A[当前故障: FAR 爆炸] --> B[头侧二值化目标 与 protected-domain 解码目标不一致]
    B --> C1[局部 chunk/块通过率上移]
    B --> C2[protected-domain hard pair 漏检]
    B --> C3[低 FPR 尾部未被直接优化]
    B --> C4[早期 same-loss 主导与几何漂移]
    C1 --> D1[DPN / OrthoHash / CSQ / MDSHC]
    C1 --> D2[Soft block surrogate / ECCT-lite]
    C2 --> D3[Masked Circle / XBM / pseudo-erasure mining]
    C3 --> D4[pAUC / TPR@FPR / LibAUC]
    C4 --> D5[RKD / Group Loss / DHD]
    D1 --> E[固定 decoder 的短期修复路线]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    E --> F[若仍不足: neural decoder surrogate]
    F --> G[再不足: joint code/decoder design]
```

## 优先候选方法总表

| 方法名 | 年份 | 核心思想 | 公开代码 | 是否可直接用于 protected-domain | 改造难度 | 预期效果 | 主要风险与注意事项 | 来源 |
|---|---:|---|---|---|---|---|---|---|
| Learning Hash Codes via Hamming Distance Targets | 2018 | 直接优化“样本对落入某个 Hamming 半径目标内”的概率，对二值判定边界非常贴近 | 本次检索未见明确官方仓库 | 需改造 | 低-中 | 短期 | 原版是全局半径，不是块级/all-pass；必须改成 per-block/accept 概率 | 论文citeturn15search0turn15search2 |
| DPN | 2020 | 用可微 polarization loss 把每个 bit 的连续输出推离 0，降低 sign 量化误差 | 官方 | 需改造 | 低 | 短期 | 若不加块级约束，可能把“整体更极化”变成“局部更同质” | 论文citeturn24view2turn27view1 代码citeturn14search1 |
| CSQ | 2020 | 用 Hadamard/伯努利构造 hash centers，优化中心相似度而非局部 pair/triplet | 官方 | 需改造 | 中 | 短期 | 中心法偏全局；对 open-set/未见身份迁移要谨慎 | 论文citeturn24view0turn32search3 代码citeturn32search0 |
| OrthoHash | 2021 | 用单一余弦目标把连续码对齐到二值正交目标，兼顾类间分离与量化误差 | 官方 | 需改造 | 中 | 短期 | 正交中心对局部块稳定性没有原生保证 | 论文citeturn24view1turn27view2 代码citeturn14search9 |
| CIBHash | 2021 | 用对比学习 + 信息瓶颈 + 概率二值层，抑制无关信息进入 hash code | 官方 | 需改造 | 中 | 短期-中期 | 更擅长去噪与视图一致性，不直接管 decoder accept 尾部 | 论文citeturn19search4turn28view5 代码citeturn19search1 |
| Deep Hash Distillation | 2022 | 用 self-distillation 约束不同增强视图的哈希一致性，降低增强导致的码不稳定 | 官方 | 需改造 | 低-中 | 短期 | 解决稳定性但不自动抬高 impostor margin | 论文citeturn24view4turn27view4turn27view5 代码citeturn19search3 |
| MDSHC | 2023 | 学习最小距离分离的 hash centers，显式抬高中心间 Hamming 距离下限 | 官方 | 需改造 | 中 | 短期-中期 | 适合做辅助中心正则，不宜单独替代 block-aware 目标 | 论文citeturn20search2 代码citeturn20search7 |
| DNPH | 2024 | neighborhood-aware proxy + uniform distribution constraint，提高离散码判别性并压相关/偏置 | 官方 | 需改造 | 中 | 短期-中期 | 原始任务是 cross-modal retrieval；要抽取其“均匀位分布/代理邻域”思想 | 论文摘要citeturn22search0turn21search8 代码citeturn28view0 |
| Circle Loss + XBM | 2020 | Circle Loss 动态加权难 pair；Cross-Batch Memory 让 hard negative 暴露不再受 batch 限制 | 部分官方 | 是 | 低 | 短期 | 若分数仍是 raw cosine，就会重演“训练目标错位”；必须换成 masked/protected score | Circle 论文citeturn24view9turn27view12 XBM 论文citeturn29search2turn29search3 XBM 代码citeturn29search9 |
| RKD | 2019 | 蒸馏 teacher 的 pairwise distance/angle 关系，保持几何结构 | 官方 | 是（辅助项） | 低 | 短期 | 你自己的 Week11G 已经说明“几何保持有帮助，但单独不够” | 论文citeturn24view5turn27view9turn27view10 代码citeturn7search8 |
| Group Loss | 2020 | 用可微 label propagation 在组层面形成低密度边界，超越单纯 pair/triplet | 官方 | 需改造 | 中 | 短期-中期 | 需要非常小心地设计 batch/group，不然图传播会不稳定 | 论文citeturn24view8turn27view11 代码citeturn9search3 |
| 低 FPR 直接优化 | 2021-2023 | 直接优化 TPR@FPR、OPAUC/TPAUC 或其可微 surrogate，把训练重心放到 ROC 左上角 | 官方库 | 是 | 中 | 短期 | 依赖“分数足够接近真实 accept 事件”；若 surrogate 校准差，优化会失真 | TPR@FPRciteturn25view3 pAUC-DROciteturn25view4 LibAUCciteturn25view0 |
| ECCT / DM-ECCT / MM-ECCT | 2022-2025 | 用 parity/mask 结构感知的 masked self-attention 做神经解码器；多 mask 能学到更丰富的位关系 | 官方 | 需改造 | 中-高 | 中期 | 可能过拟合当前 decoder；而且 ECCT 也有 error floor 风险 | ECCTciteturn24view10turn27view6turn27view7 DM-ECCTciteturn24view11 MM-ECCT/代码citeturn24view12turn17search3 error floorciteturn26view7 |
| Learning Linear Block ECC / GNBP / Factor Graph Optimization | 2022-2024 | 联合学习码结构与解码器，或对 BP 因子图做可微优化，最终把“码+解码”一起设计 | 官方 | 需改造 | 高 | 长期 | 这已接近协议层变化，必须追加安全/标准评审，不适合第一批实验 | E2E 码学习citeturn24view13turn27view8 GNBPciteturn30search0turn30search14 因子图优化citeturn30search10turn30search12 |

## 候选方法的可行改造建议

**Hamming Distance Targets**：最适合被改造成你的 **soft accept surrogate**。把“进入某个全局 Hamming 半径”的概率改成“每个逻辑块进入容忍半径的概率”并取乘积，得到 \(p_{\text{acc}}=\prod_{g=1}^{32} p_g\)。训练损失可以直接写成  
\[
L_{\text{acc}}=-y\log p_{\text{acc}}-(1-y)\log(1-p_{\text{acc}})
\]  
采样上只用 train-fold pair，并对 \(p_{\text{acc}}\) 最高的 impostor 做 top-k 过采样。schedule 上前 200 step 不要拉大 same-loss，只训 \(L_{\text{acc}}+L_{\text{imp-tail}}\)。评估看 surrogate ECE、block accept delta、worst-fold FAR。实现难度低到中。

**DPN**：建议不要整码一刀切地“更极化”，而要做 **块内极化**。可用  
\[
L_{\text{pol}}=\frac{1}{32\cdot24}\sum_{g,r}\max(0,m_{\text{pol}}-|z_{g,r}|)
\]  
但只对“当前被判为弱块”的位置加权。采样不变。schedule 建议在 step 200 之后再逐步加上，避免早期 same-loss dominance 叠加极化把 impostor 一起拉近。评估重点是 near-zero logit rate、erasure 后 block pass 稳定性、local bit collapse。

**CSQ**：不要直接把“身份类中心”硬塞到 open-set 验证里，而是把它改成 **逻辑块级中心正则**。可先把 768 维输出聚成 32 个逻辑块 summary，再让同一 finger 的块 summary 贴近 fold-local center、不同 finger 远离不同 center。采样用 identity-balanced batch。schedule 放在模型已具备基本受保护域可解码性之后，权重只做辅助。评估重点看 block-level center separation、mean abs offdiag corr、false-accept pairs 的中心重叠度。

**OrthoHash**：和 CSQ 类似，但更适合做 **块级正交目标**。把每个逻辑块对齐到一个 32-bit orthogonal target，而不是仅对全码做正交。损失可写成块级 cosine CE；采样仍然 train-fold only。schedule 建议 step 200 后加入 \(0.05\sim0.15\) 的小权重。评估重点看 local bit collapse、块间相关、以及最危险 impostor 对的 weakest-block distance。

**CIBHash**：它最值得借的是“信息瓶颈 + 视图一致性”，不是它的无监督设定。你这里可以把“两种视图”改成 **pseudo-erasure view** 与 **reliability-jitter view**，让同一 genuine pair 在轻微擦除/权重扰动下仍产生相近的块通过率向量。损失可写成  
\[
L_{\text{view}} = 1-\cos(h^{(a)},h^{(b)})+\eta\|p_{\text{block}}^{(a)}-p_{\text{block}}^{(b)}\|_1.
\]  
评估重点是 same-finger 的 protected-domain 稳定性，而不是全局 retrieval 指标。

**Deep Hash Distillation**：这是做 same-finger stability 的好副手。建议把 augmentation 从普通图像增强替换成 **train-fold 内的软擦除、可靠度抖动、小幅 nuisance dropout**，并约束不同视图在 protected-domain 下的 block pass vector 一致。schedule 可从一开始就开，但权重低于 tail-impostor objective。评估重点看 genuine flip reduction、wrong-key/no-key 不退化、以及 per-block genuine variance。

**MDSHC**：最适合当 **“中心太近”问题的保险丝**。可以在 train identity prototype 上构造最小间距分离中心，并把 false-accept 高频 identity 的 prototype 强制重新分离。采样要对 top tail identities 过采样。schedule 放在模型进入稳定期后。指标看 top identities 对应的假接受占比、center pair minimum distance、以及新出现 false-accept 是否转移到未见身份。

**DNPH**：原论文的 cross-modal 设定不必照搬，真正有用的是“proxy neighborhood + uniform distribution constraint”。你可以把 proxy 从类别改为 **decoder-risk cluster**：例如把高 block-score impostor 对聚成若干风险簇，让模型学会把这些簇从 genuine neighborhood 中剥离；同时加块内均匀分布正则，抑制某些 block 一直输出同一模式。评估重点看 block entropy、mean abs corr、hard-risk cluster recall。

**Circle Loss + XBM**：这是我认为最值得立刻工程化的一项。关键不是沿用 raw cosine，而是把相似度定义成 **masked/protected score**，例如 \(s=1-p_{\text{acc}}\) 或 \(s=-\text{CVaR}_k(\text{chunk error})\)。XBM 队列里也不能放普通近邻，而要放 train-fold-only 的 high-\(p_{\text{acc}}\) impostor 和 hardest genuine drift pairs。schedule 上可以从 step 0 就用，但 same-loss 权重必须很低。评估重点看 hard pool hit-rate、tail impostor active fraction、以及 XBM 中 top negatives 的 protected-domain overlap。

**RKD**：证据已经说明它**不能单独救场**，但它仍然应保留为副损失。建议只在 impostor，特别是“R0 远、当前被拉近”的 protected-risk impostor 上使用；并且 distill 的对象不止可以是 raw embedding 距离，也可以是 32 个逻辑块 summary 的 pairwise relation。schedule 从 step 0 开低权重即可。指标看 pairwise geometry drift、false-accept pairs 的 R0 rank percentile、以及 geometry 保持是否换来了 block accept 改善。

**Group Loss**：它适合拿来处理“pairwise loss 看不见的小团簇假接受”。建议一个 batch 中同时放入：同一 finger 的多样本、其 protected-domain top risk negatives、以及若干 tail identities，构图后在逻辑块 summary 上做 differentiable label propagation。schedule 建议在 basic surrogate 稳定后加上。指标看 fold/source/tail concentration 是否下降，以及 false-accept 是否从集中簇变为均匀少量噪声。

**低 FPR 直接优化**：这是本报告最强烈建议引入的主目标之一。把 score 定义成上面的 \(p_{\text{acc}}\) 或软 block accept score，然后直接优化 OPAUC/TPAUC，或者 TPR@FPR=0.02/0.03。采样上要配合 cross-batch cache 或者 delayed ranking estimation，不然小 batch 里低 FPR 排名信号太稀。schedule 上，建议前 200 step 只训 \(L_{\text{acc}}+L_{\text{pAUC}}\)，200 之后再慢慢恢复 same-loss。评估不能只看整体 AUC，必须输出 tail pAUC、TPR@target FPR、worst-fold FAR。

**ECCT / DM-ECCT / MM-ECCT**：这些方法最有价值的不是“拿来替换你的线上 decoder”，而是作为 **train-time neural surrogate**。可构造一个 ECCT-lite：输入是每对样本的块内 mismatch 概率、可靠度、擦除指示与可选 syndrome-like residual，输出每个 block 的通过概率与最终 accept 概率；mask 不必来自一般线性码的 PCM，而是来自你现有逻辑块/重复位置结构。采样严格 train-fold only，用当前固定 decoder 生成伪标签训练 surrogate。评估必须额外报告 surrogate calibration、不同 erasure ratio 下的一致性，以及是否出现类似 ECCT 文献说的 error floor。

**Learning Linear Block ECC / GNBP / Factor Graph Optimization**：这是长线，不是第一批实验。只有当“固定 decoder + 受保护域 surrogate + 低 FPR 优化”已经 mechanism-positive，你才值得投入联合学习码/图/解码器。否则，它会把“loss 错位”问题放大成“协议层也一起变动”的双重不确定性。若未来进入这一阶段，指标必须增加 security review、template unlinkability、renewability，以及 decoder 变体鲁棒性。

## 路线图与资源估计

短期路线的目标不是“一步做到 R0 安全区”，而是先验证**固定 decoder 线还能不能被 decoder-aware 目标救回来**。如果短期方案连 mechanism-positive 都拿不到，应及时停止这条 head-side 线路，而不是继续堆更多几何/中心/蒸馏技巧。这个判断与当前审计结论是吻合的。fileciteturn0file2

| 时间窗 | 里程碑 | 主要工作 | 建议资源 | 主要风险 | 回退策略 |
|---|---|---|---|---|---|
| 1–2 个月 | 确认 fixed decoder 线是否可救 | 实现 soft all-pass surrogate、masked XBM mining、pAUC/TPR@FPR，完成 train-fold-only 三折 ablation | 1 张 24GB–48GB GPU，约 60–120 GPU 小时；不新增数据，仅新增 train-fold pair/cache | surrogate 校准差；小 batch 低 FPR 学不到；hard mining 漂移 | 若 surrogate ECE 高，退回方案 B；若两方案都无 signal，停线 |
| 3–6 个月 | 若短期有 signal，再做 neural surrogate | ECCT-lite / GNBP surrogate、nested CV、confirmatory seeds、decoder robustness | 1–2 张 24GB–48GB GPU，约 150–300 GPU 小时 | 过拟合当前 decoder；compute 激增；error floor | 保持固定 decoder，不改协议，只做 surrogate；若不稳，退回手工 soft surrogate |
| 6–12 个月 | 若固定 decoder 已接近可用，再考虑 co-design | 学习因子图/块结构/码结构，附加 BTP 安全评测与标准化审计 | 2–4 张 GPU，约 300–800 GPU 小时，需额外安全评审 | 协议漂移；论文可比性下降；安全属性需重做 | 仅在前两阶段成功后启动，否则不建议进入 |

无论哪一阶段，都要坚持三条协议红线：  
其一，**candidate selection 只用 dev，不碰 DB1 final / DB2 / holdout 选型**；  
其二，**identity-disjoint 与 nested CV**，防止 train/test overlap 带来乐观偏差；  
其三，**不输出 raw bits / helper / protected templates**，只输出聚合诊断。citeturn26view0turn24view15turn26view2

```mermaid
gantt
    title 受保护域 block-aware binary learning 路线图
    dateFormat  YYYY-MM-DD
    section 短期
    Soft all-pass surrogate + 校准        :a1, 2026-05-26, 14d
    pAUC / TPR@FPR + masked XBM          :a2, after a1, 14d
    三折 ablation + dev 选型             :a3, after a2, 21d
    section 中期
    ECCT-lite / GNBP surrogate           :b1, after a3, 35d
    nested CV + confirmatory seeds       :b2, after b1, 28d
    section 长期
    code/graph co-design + security audit :c1, after b2, 90d
```

## 最优先试验方案

**方案 A：PDS-pAUC（Protected-Domain Soft surrogate + pAUC）**

这是我最推荐先做的一条线，因为它最直接对齐了你的核心病灶：**训练分数必须近似 protected-domain accept 事件，而优化目标必须盯住低 FPR 区域**。方法上，输入仍然是当前 A2 + head 输出，但 pair score 不再是 raw cosine/Hamming，而是一个软解码器：

```python
# 伪实现：protected-domain 软接受分数
# h1, h2: 当前 head 输出 logits, shape [B, 768]
# rel: train-fold 内固定的可靠度/位置权重, shape [768]
# 32 个逻辑块，每块 24 个位置

def soft_pd_accept(h1, h2, rel, alpha=3.0, tau_e=0.05, tau_p=0.08, erase_q=0.35):
    b1 = torch.tanh(alpha * h1)
    b2 = torch.tanh(alpha * h2)

    # soft mismatch 概率，0 表示相同，1 表示相反
    diff = 0.5 * (1.0 - b1 * b2)          # [B, 768]
    diff = diff.view(-1, 32, 24)
    rel  = rel.view(1, 32, 24)

    # soft erasure：训练时可对 erase_q 做轻微 jitter，如 U(0.30, 0.40)
    q = torch.quantile(rel, erase_q, dim=-1, keepdim=True)
    keep = torch.sigmoid((rel - q) / tau_e)

    # 每块的 soft error rate
    err = (keep * rel * diff).sum(-1) / (keep * rel).sum(-1).clamp_min(1e-6)  # [B, 32]

    # 每块通过概率：误差越低，通过概率越高
    p_block = torch.sigmoid((0.5 - err) / tau_p)  # [B, 32]

    # all-block-pass 的 soft 近似
    p_accept = p_block.prod(-1)  # [B]
    return p_accept, p_block, err
```

建议损失写成  
\[
L = 1.0L_{\text{pd-bce}}
+0.4L_{\text{pAUC}}
+0.3L_{\text{circle-xbm}}
+\lambda_{\text{same}}(t)L_{\text{same}}
+0.15L_{\text{RKD-imp}}
+0.2L_{\text{chunk-CVaR}}
+0.03L_q+0.05L_{\text{bal}}.
\]  
其中 \(\lambda_{\text{same}}(t)\) 建议为：0–200 step 取 0.02，200–600 线性升到 0.20，600–1000 再升到 0.45。hard mining 只从 train-fold-only pair cache 中取 top 1% 的高 \(p_{\text{acc}}\) impostor；XBM memory 建议 4096–8192。RKD 只蒸馏 impostor。chunk-CVaR 则对每个 impostor pair 取最差的 top-4 block error 均值。

建议代码模块与输出如下：  
`src/pd_soft_decoder.py`、`src/loss_pauc.py`、`src/masked_xbm_miner.py`、`src/chunk_cvar.py`、`run_week12a_pds_pauc.py`。  
输出文件推荐：  
`results/soft_decoder_calibration.json`  
`results/protected_tail_paauc.json`  
`results/masked_hard_pool_overlap.json`  
`results/chunk_cvar_audit.csv`  
`results/block_pass_histograms.json`  
`results/fold_gate_summary.json`  
`results/week12a_decision.json`  
`reports/week12a_pds_pauc_report.md`

我建议给这个方案设两层门槛：

```yaml
mechanism_positive:
  FAR_relative_reduction_vs_R1bB_min: 0.40
  FAR_relative_reduction_vs_R1bA_min: 0.60
  GAR_min: 0.28
  impostor_flip_min: 0.43
  block_accept_delta_vs_R0_max: 0.05
  chunk_distance_lt_0_20_rate_max: 0.04
  surrogate_ECE_max: 0.05
  wrong_key_no_key_not_degraded: true
  candidate_selection_uses_dev_only: true

full_gate:
  FAR_max: 0.03
  GAR_min: 0.23
  impostor_flip_min: 0.45
  block_accept_delta_vs_R0_max: 0.02
  worst_fold_FAR_max: 0.05
  effective_rank_min: 24
  mean_abs_offdiag_bit_corr_max: 0.22
  wrong_key_GAR: 0.0
  no_key_GAR: 0.0
```

如果这个方案拿不到 mechanism-positive，**就不要立即跳 joint code learning**；先看方案 B。

**方案 B：MHM-ChunkCVaR（Masked Hard Mining + Chunk-CVaR Margin）**

这是低风险、快迭代的备选路线。它不需要神经 decoder surrogate，而是把 hand-crafted soft decoder 只用于采样和块级损失。建议损失写成  
\[
L = 0.8L_{\text{circle-masked}}
+0.4L_{\text{chunk-CVaR-margin}}
+0.1L_{\text{pol}}
+0.1L_{\text{ortho-block}}
+\lambda_{\text{same}}(t)L_{\text{same}}
+0.1L_{\text{RKD-imp}}
+0.03L_q+0.05L_{\text{bal}}.
\]  
其中  
\[
L_{\text{chunk-CVaR-margin}}
=
\mathbb{E}_{(i,j)\in \mathcal{N}_{\text{hard}}}
\Big[\max(0,m-\text{meanTopK}(\hat d^{(1)}_{ij},...,\hat d^{(32)}_{ij}))^2\Big]
\]
这里 \(\hat d^{(g)}\) 是每个逻辑块的软错误率；topK 取最差 4 块。miner 用 masked XBM，只看 train-fold-only 的高风险 impostor。same-loss schedule 与方案 A 相同。

建议模块：  
`src/protected_miner.py`、`src/masked_circle_loss.py`、`src/chunk_cvar_margin.py`、`src/block_ortho_regularizer.py`、`run_week12b_mhm_chunkcvar.py`。  
输出文件：  
`results/chunk_margin_trajectory.csv`  
`results/xbm_hit_rate.json`  
`results/bit_polarization_audit.csv`  
`results/local_collapse_vs_baseline.json`  
`results/protected_topk_impostors.csv`  
`results/week12b_decision.json`

建议门槛稍弱于方案 A：

```yaml
mechanism_positive:
  FAR_relative_reduction_vs_R1bB_min: 0.25
  FAR_relative_reduction_vs_R1bA_min: 0.50
  GAR_min: 0.28
  impostor_flip_min: 0.42
  block_accept_delta_vs_R0_max: 0.08
  chunk_distance_lt_0_20_rate_reduction_min: 0.50
  wrong_key_no_key_not_degraded: true

full_gate:
  与方案 A 相同
```

**两方案的实施逻辑**很明确：  
先跑方案 A，因为它最贴题；  
若 A 因 surrogate 校准失败而不稳，跑 B；  
若 B 也没有 signal，基本可以认定“固定 decoder 的 head-side line 已接近穷尽”；  
只有在 A 或 B 至少拿到 mechanism-positive 之后，才值得立项 ECCT-lite / GNBP surrogate。

## 开放问题与限制

第一，本报告对“公开代码可得性”的判断以本次检索为准；少数方法我能确认论文与 GitHub，但不能保证仓库更新状态与可复现实验环境完全可用。  
第二，ECCT / GNBP 一类方法虽然很有潜力，但它们来自通信编码场景；把它们转成 biometric protected-domain surrogate 需要额外处理输入表示、mask 设计和校准问题，因此我把它们放在中期，而不是最先。citeturn24view10turn24view13turn30search0  
第三，安全性方面，近年的 BTP 文献已经说明“识别性能改进”不自动等价于“模板更安全”；任何引入新 hash center、可学习码结构、或 neural decoder 的方案，都必须额外做 unlinkability / irreversibility / revocability 审计。citeturn24view15turn26view2turn26view3  
第四，如果 short-term 两个方案都失败，我的判断会偏向：**不是再加一个 trick，而是及时停掉当前 fixed-decoder head-only 线路**。这不是悲观，而是为了防止继续在一个已被审计证明错位的目标上消耗时间。