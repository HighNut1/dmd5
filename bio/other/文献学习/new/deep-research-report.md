# Secure Template 与 Bit Stability 瓶颈深度研究报告

## 执行摘要

从你在会话中提供的 Week8C–Week9I 结果看，项目已经非常明确地走到了**“表示瓶颈”而不是“解码/ECC瓶颈”**阶段。证据链条是连续且一致的：Week8C 里 ACP-KOST 家族虽然在部分 dev EER 上出现过局部改善，但整体 `dev_balanced` 全部劣于 E0；Week8D 证明 Week8C 的 `DB1 diagnostic balanced=0.0` 主要是 evaluator/path bug，而不是模型真的“完美”；Week9A–9B 说明最小 secure-template 链条可以跑通，但在 32-bit 安全位下，最好的 no-train / stable-bit / stronger-ECC 方案也只到 `GAR≈0.20 @ FAR≈0.023`；Week9C 的 oracle/ceiling 审计进一步确认 **ECC 不是主瓶颈**；Week9D 的线性 bit-head 在 seen identities 上把 `dev_GAR` 拉到 `0.95+`，却在 Week9E/9F 的 identity-disjoint holdout/CV 中完全不能复现；Week9G 的已有表征筛选与 Week9I 的 small-CNN 指纹专用表示，也都没有胜过 Week9F 的 no-train replay。综合来看，当前最可信、最严格协议下的可复现实心基线仍然是 **Week9F 的 `C0_SIMHASH_REPLAY`：`CV holdout_GAR/FAR = 0.203288 / 0.022436`**，而不是 Week9D 的 seen-identity 高分。  

这说明你们现在真正要攻克的是：**如何得到一种 fingerprint-native、identity-disjoint 可泛化、bit-wise 稳定且最终可安全哈希的表示**。继续在现有 frozen A2 embedding 上堆线性 head、堆 decoder、堆 simple ECC，边际收益已经被 Week9C/9F 证明接近耗尽。文献也和这个判断高度一致：一方面，很多 generic cancelable / similarity-preserving 方案在 stolen-token 或 multiple-record 场景下会遭遇 linkability、authentication 或 similarity-based attacks；另一方面，指纹领域更有效的路线通常都依赖**系统特定设计、对齐/分割/纹线方向/细节点等指纹先验**，而不是把通用 hash/二值化模块直接盖在任意 embedding 上。citeturn29view0turn38academia0turn38academia1turn30view0turn25academia1

基于实验与文献，我的主结论是：**短期不要再继续“线性 head only”“旧 embedding 筛选”“small-CNN 从 safe pool 直接硬训”这三条已被判负的路线。**最值得推进的新主线，是我下面提出的**“指纹教师引导稳定码网络”**（Minutiae-Teacher Stable Code, MTSC）：把 FingerNet/SourceAFIS/DeepPrint 一类 fingerprint-native prior 当作**教师或结构先验**，在 expanded safe pool 上做 **identity-disjoint stable-code 学习**，先把 holdout genuine flip 从 `~0.38–0.42` 压下去，再谈 secure sketch / final hash。与此同时，Week10 应先做三件低成本动作：**bit reliability mask 审计、protected score calibration 扫描、hard-negative/domain-drift drill-down**。如果这三件事都看不到迁移正信号，那么应尽快转向 failure-aware paper pack，而不是继续盲训。citeturn31view0turn24academia0turn24academia2turn28academia0turn28academia1turn6view0turn7view0

## 现状与约束

以下表格根据你在会话中贴出的 Week8C、Week8D、Week9A–Week9I 报告与 `decision.json` 手工整理。除非另行说明，`balanced`/`balanced error` 越低越好；`EER` 越低越好；`GAR` 越高越好；`FAR` 越低越好。自 Week9 起，主决策指标从单纯 `EER` 转向 **固定安全位数下的 `GAR/FAR/wrong-key`**，这是合理的：secure-template 不是只看 threshold-free 排序能力，而是要在实际安全 operating point 下工作。

### Week8 的面板修复与 A2 no-train 基线

| 项目 | 关键数值 | 解释 |
|---|---:|---|
| Week8C E0 A2 replay | `dev_balanced=0.252735`, `dev_EER=0.250306` | Week8C 中最稳的开发基线 |
| Week8C E1 ACP-hash | `0.277402 / 0.224184` | EER 变好，但 balanced 变差 |
| Week8C E3 +align | `0.295214 / 0.234149` | 同上，说明 operating point / calibration 问题明显 |
| Week8C E4 +local | `0.287575 / 0.228160` | 未超过 E0 |
| Week8C E5 +token-consistency | `0.296108 / 0.238073` | 未超过 E0 |
| Week8C2 evaluator repair | `exact diagnostic pairs=0`, `recovered pairs=51040`, `genuine=1120`, `impostor=49920` | Week8C 中 `diag_balanced=0.0` 是 evaluator/path bug，不是模型真实表现 |
| Week8D A2_KOST_FWHT_TANH768 | `db1_inner_bal=0.252735`, `composite_dev_bal=0.310615`, `diag_bal=0.340217`, `wrong_key=0.160714` | 识别可跑通，但安全 smoke fail |
| Week8D A2_WALSH_BINARY768 | `0.270323 / 0.307261 / 0.326930 / 0.013889` | wrong-key 降很多，但仍 fail |
| Week8D A2_SIMHASH_RP768 | `0.266303 / 0.302280 / 0.322200 / 0.009921` | Week8D 最合适的 secure no-train 入口，wrong-key smoke pass |

**最关键结论**：Week8C 的 evaluator 问题已经澄清，此后不应再把 `diag_balanced=0.0` 当成模型证据；真正该关注的是 **ACP-KOST 在 dev 上没有超过 E0，而 A2_SIMHASH_RP768 成为后续 secure-template 链条的合理起点**。

### Week9A–Week9I 的主线结果

| 阶段 | 最佳配置 | 安全位数 | 主指标 | diagnostic | 最关键结论 |
|---|---|---:|---:|---:|---|
| Week9A | A2_SIMHASH_RP768 + block=24 | 32 | `dev_GAR/FAR = 0.190430 / 0.023087` | `0.236607 / 0.031550` | 最小 secure-template 原型可行，但恢复率低 |
| Week9B | stable_topk768 + erasure_weighted | 32 | `0.204427 / 0.022874` | `0.186607 / 0.024479` | stable bits + stronger decoder 有小幅提升 |
| Week9C | block_t_error ceiling | 32 | `0.190430 / 0.023087` | `0.236607 / 0.031550` | oracle ceiling 不高于 Week9B，**ECC 不是主瓶颈** |
| Week9D | H3_STABILITY_HEAD + erasure_weighted | 48 | `dev_GAR/FAR = 0.951497 / 0.018092` | `0.313393 / 0.091326` | seen identities 上极强，但 diagnostic FAR 爆掉，明显过拟合 |
| Week9E | G2_CONSERVATIVE_IDREG_HEAD + majority | 32 | `holdout_GAR/FAR = 0.186469 / 0.020833` | `0.291071 / 0.036779` | 身份不重叠 holdout 无法复现 Week9D |
| Week9F | C0_SIMHASH_REPLAY + erasure_weighted | 32 | `CV holdout_GAR/FAR = 0.203288 / 0.022436` | `0.195536 / 0.026335` | **最可信 baseline 是 no-train replay**；linear head family failed |
| Week9G | G2_RMDG_DG + WALSH + weighted_majority | 64 | `0.141439 / 0.022837` | `0.199702 / 0.044658` | 已有 Week7A 表征筛选失败 |
| Week9I | I2_STABLEDG_SMALLCNN + WALSH + erasure_weighted | 32 | `0.095884 / 0.022066` | `0.207500 / 0.048730` | small-CNN 指纹表示继续失败，FAR 合格但 GAR 大幅下降 |

**最关键结论**：如果只看最可信协议（identity-disjoint holdout / CV），当前需要打败的真正基线不是 Week9D，而是 **Week9F 的 `0.203288 / 0.022436`**。Week9I 说明“把数据池扩大后用 small-CNN 从头/轻量训练”并没有自动解决问题。

### Bit flip、oracle ceiling 与 safe pool 约束

| 指标 | 数值 | 含义 |
|---|---:|---|
| Week9B stable_topk 128（SIMHASH） genuine flip | `0.352801` | 就算挑了更稳定 bit，同指 still 高翻转 |
| Week9B stable_topk 128 impostor flip | `0.517339` | 异指接近随机是好现象，但 genuine 仍太差 |
| Week9C mean genuine errors（SIMHASH） current_inner | `311.564 / 768` | 当前域 same-finger 平均错超 40% |
| Week9C mean genuine errors（SIMHASH） db1_inner | `266.454 / 768` | DB1 较好，但仍远高于 secure sketch 理想区间 |
| Week9C oracle gain vs Week9B | `-0.013997` | 即使 oracle-style 总错误阈值也救不回 GAR，说明是表示问题 |
| Week9E G2 train / holdout flip | `0.031649 / 0.402219` | train 学到，holdout 不学到，经典 identity-overfit |
| Week9F C2 train / holdout flip | `0.008121 / 0.352986` | 3-fold CV 再次证明同样现象 |
| Week9I I2 holdout flip（WALSH） | `0.417693` | small-CNN 未见身份仍非常不稳 |
| Week9H safe pool | `85 identities / 1680 rows` | 比 Week9F 的 `23 / 384` 大很多，但仍不足以让 small-CNN 自发成功 |
| Week9H current vs db1 rows/identity 中位数 | `48 vs 8` | source imbalance 很强，可能导致 domain drift 与 shortcut learning |

**最关键瓶颈可一句话概括**：**holdout same-finger bit flip 一直压不下去**。当 `holdout genuine flip` 维持在 `~0.35–0.42`，而 impostor 又接近 `0.5` 时，任何 secure sketch / repetition / majority / erasure 只能做局部补救，不可能根本抬高 `GAR @ FAR≈0.023`。

## 文献回顾

这条技术线的外部文献有四个非常清晰的主题。第一，**generic cancelable schemes 往往在 stolen-token 场景下不稳**；第二，**helper data / ECC 不是免费午餐**，当表示熵不够时，secure sketch/fuzzy commitment 仍可能泄露或被多记录攻击；第三，**固定长度、指纹特定的 representation** 是更有希望的上游；第四，最近几年更强的方向，是**直接学习 stable code，再用 application-specific string + cryptographic hash 收口**。citeturn29view0turn38academia0turn38academia1turn30view0turn15academia0turn25academia0turn12academia1turn31view0

### 重点论文与工程资产

| 文献 / 资产 | 主要结论 | 对当前项目的借鉴 | 实现难度 / 许可与数据 |
|---|---|---|---|
| Lahmidi et al., 2022, *On the methodology of fingerprint template protection...* citeturn29view0 | 指纹模板保护**不宜过度泛化**；应围绕被保护系统的采集、特征与匹配流程做“系统特定”设计 | 直接支持你们放弃 generic ACP-KOST 叠模块，转向 fingerprint-native、matcher-aware 路线 | 论文开放获取；方法可自实现；强调 FVC2002/DB1/DB2 等传统指纹基准 |
| Jin et al., 2017, *IoM Hashing* citeturn38academia0 | IoM/GRP/URP 是 ranking-based LSH 的典型两因子 cancelable 方案，强调 scale-invariance 与 transform-domain matching | 用来理解你们 KOST/IoM 根系的初衷：相似性保持 + 二值/离散化 | 论文可得；代码未在本文档中核验 |
| Atighehchi et al., 2020, *Cryptanalysis of IoM* citeturn38academia1 | 在 stolen-token 情景下，GRP-IoM / URP-IoM 会遭受 authentication 与 linkability 攻击 | 强烈提醒：**相似性保持越强，越可能暴露攻击面** | 理论/攻击实现难度中等；适合做你们 helper/linkability audit 的攻击模板 |
| Jiang et al., 2023, *Cancelable biometric schemes for Euclidean metric and Cosine metric* citeturn30view0 | 现实深度表征多是 Euclidean/Cosine；简单 LSH/随机投影在 stolen-token 下不够，需要 many-to-one obfuscation（如 modulo）来抵抗 similarity-based / linear-inequality 攻击 | 为你们的“不是简单 SimHash/Walsh，而是加 many-to-one 模块”的保护层设计提供可行启发 | Open access；主要在 face 数据上验证；代码来源未核验 |
| Dodis et al., 2006, *Fuzzy Extractors / Secure Sketches*；Wang et al., 2011 理论分析 citeturn15academia0turn25academia0 | secure sketch/fuzzy extractor 提供形式化框架，但 multiple enrollment / compromise 会带来信息泄漏—攻击—复用性的三方权衡 | 你们 Week9C 的结论和它一致：**先要有足够稳定的表示，再谈 secure sketch** | 理论基础必读；不是现成工程实现 |
| Keller et al., 2020, *Fuzzy Commitments Offer Insufficient Protection...*；Zhu & Wang, 2024, *IronMask attack* citeturn12academia1turn42academia2 | 即便是深度模板，若熵不够、ECC 结构可利用，多记录/重建攻击仍然现实 | 直接支持你们当前谨慎态度：**helper-data leakage audit 必须先于 privacy audit** | 攻击复现实验难度中等；很适合拿来定义 Week12 前的“禁入条件” |
| Song et al., 2024, *BioDeepHash* citeturn31view0 | 用 deep hashing 把同人样本直接映射到 stable code，再加 application-specific string 与 cryptographic hashing；目标是**避免 ECC，并最终不存会泄露原始生物信息的数据** | 这是你们当前最相关的“新范式”：**不是先拿 embedding 再后处理成 bit，而是直接学 stable code** | 论文公开；当前检索未得到官方可核验代码许可证；需自实现或复现 |
| Tang et al., 2017, *FingerNet* citeturn24academia2 | 把 orientation、segmentation、enhancement、minutiae extraction 融入统一网络，显示**指纹先验与深度学习结合**有效 | 强烈支持你们下一步加入纹线方向/分割/细节点先验，而不是从 small-CNN 裸学 | 论文称代码公开；仓库许可证需二次核验 |
| Engelsma et al., 2019, *Fixed-Length Representation*；*DeepPrint* 2019 citeturn19academia3turn24academia0 | 固定长度、指纹特定 embedding 可以在速度与识别上逼近甚至优于传统 minutiae/COTS；DeepPrint 还强调固定长度表征更适合后续安全处理 | 这是“为什么你们应该做 fingerprint-native fixed-length rep，而不是 generic A2 hash”的核心证据 | 论文公开；本轮未检到官方许可证明确的原始开源实现 |
| Grosz et al., 2022, *Minutiae-Guided ViT*；Qiu et al., 2024, *IFViT* citeturn28academia0turn28academia1 | ViT + minutiae guidance、dense registration、可解释对齐能显著提升固定长度指纹匹配 | 给你们提供了“先对齐/注册，再出 stable representation”的强启发 | 计算成本中高；代码/许可证需核验；实现门槛高于 FingerNet/SourceAFIS |
| Wijewardena et al., 2022, *Fingerprint Template Invertibility* citeturn32view0 | deep templates 相比 minutiae 更抗黑盒重建，但在同网络/白盒评估下依然可被利用 | 说明**即便上游换成深度指纹表征，也仍需 final cryptographic hash** | 主要是风险评估论文；非常适合写进安全边界章节 |
| SourceAFIS 官方文档 citeturn6view0turn7view0 | 开源指纹 matcher，支持 1:1 / 1:N，相似度阈值可控，且具 algorithm transparency；Java 版本文档明确为 Apache 2.0 | 是你们最容易落地的**teacher score / sanity matcher / hard-negative miner** | 低实现门槛；许可清晰（Apache 2.0）；可优先纳入资产门控 |
| Wang et al., 2024, *CFVNet* citeturn13academia0 | 在 finger-vein 上把 stable ROI localization、compression 和 transform 集成到端到端 cancelable 网络中，性能与安全属性兼顾 | 虽非指纹，但它说明**“先局部稳定化，再做保护变换”**是实用路径 | 跨模态借鉴；不应直接照搬，但非常适合启发 ROI/稳定区域模块 |
| Shahreza et al., 2023, *Benchmarking of Cancelable Biometrics for Deep Templates*；MLP-Hash 2022 citeturn36academia0turn27academia3 | 已对 BioHashing / MLP-Hash / Bloom / IoM 等 deep-template CB 做过较系统 benchmark，且提供开源实现 | 适合作为你们未来 Week10/11 的外部 baseline 套件，而不是自己从零拼装所有对照 | 复现友好；具体许可证仍需逐仓核验 |
| Pan et al., 2026, *IMPOSE* citeturn24academia3 | 通过 identity-consistent 合成数据增强 contactless / cross-modal 指纹匹配，并提升 DeepPrint 等表征 | 适合作为更远期高风险路线：若数据量和 domain gap 成为硬约束，可考虑合成增强 | 新且研究性强，代码/数据许可需谨慎核验 |

**文献总归纳**很简单：你们的失败并不“反常”。从 IoM 到 fuzzy commitment，再到 deep templates，文献都一再表明：**保护层不能替代表示层，helper/ECC 不能替代表示熵，generic 方案往往不敌 fingerprint-native、system-specific 方案。**citeturn29view0turn38academia1turn12academia1turn31view0turn24academia0

## 失败模式分析

下表把“你们自己的数据证据”和“外部文献证据”放在一起看，会更容易判断下一步该做什么。

| 失败模式 | 你们数据中的直接证据 | 文献支撑 | 可验证假设 | 建议诊断实验 |
|---|---|---|---|---|
| **same-finger bit instability 过高** | Week9C mean genuine errors：SIMHASH 在 `current_inner=311.6/768`、`db1_inner=266.5/768`；Week9B 最稳定 128 bits 仍有 `genuine flip≈0.35`；Week9I holdout flip 仍 `~0.418` | BioDeepHash 的出发点就是“先学 stable code 再哈希”；Keller 2020 则说明当 representation 熵不够时，fuzzy commitment 保护不住 citeturn31view0turn12academia1 | 如果能把 holdout genuine flip 从 `0.38±` 压到 `≤0.30` 且不损害 impostor randomness，则 `GAR@FAR≈0.023` 应会明显抬升 | bit-wise reliability audit；随增强/姿态/源域扰动的 bit consistency 曲线 |
| **identity-specific overfit** | Week9D `dev_genuine_flip=0.0469` 但 Week9E `holdout_flip=0.4022`；Week9F 训练 head 的 `train_flip=0.0081` 却 `holdout_flip=0.3530` | Jiang 2023 讨论了 data-dependent 学习式 BTP 在场景/数据库变化时需重训；Lahmidi 2022 主张面向具体系统做保护设计 citeturn30view0turn29view0 | 线性 head 学到的是 seen-identity shortcut，而不是 fingerprint-invariant stability | leave-one-identity-family-out；head weight sparsity / activation concentration；hard-negative per-identity 热图 |
| **current vs DB1 domain drift / source imbalance** | Week8C centroid drift 很大；Week9H current rows/identity 中位数 `48`、db1 `8`；Week9I holdout domain drift `0.25–0.29` | Cross-sensor fingerprint 工作证明 domain adaptation 确实有意义；FingerNet/IFViT/CFVNet 都把稳定对齐与结构先验放在很核心的位置 citeturn22academia0turn24academia2turn28academia1turn13academia0 | 不做 source-balanced / domain-consistent 学习，模型会把来源差异当作捷径 | source classifier AUC；domain-adversarial ablation；current-only vs db1-only vs mixed 训练 |
| **calibration / operating point 问题曾经被低估** | Week8C E1/E3/E4/E5 在 EER 上局部更好，但 `dev_balanced` 全变差；Week8C diagnostic 还曾被 evaluator bug 污染 | logistic calibration / score normalization 在生物特征比较与 fusion 中是标准步骤；在 fingerprint + finger-vein 中 tanh normalization 也被证明有效 citeturn33academia2turn33academia3turn21academia1 | 部分高 GAR / 高 FAR 组合也许能通过 calibration 稍微收敛，但不可能单靠 calibration 解决 Week9I 这类大 gap | protected score calibration scan：tanh、z-score、log-reg、cohort normalization |
| **ECC / decoder 不是主瓶颈，但 helper-data 风险仍高** | Week9C 的 oracle ceiling 不高于 Week9B；Week9B/9F/9I 的 wrong-key 很干净，但 GAR 仍低 | secure sketch / fuzzy commitment 的理论分析与多个攻击工作都指出多记录 compromise 与 ECC 线性结构是长期风险点 citeturn25academia0turn42academia2turn25academia4 | 再堆 BCH/LDPC 之前，必须先确认表示稳定性真的达标，否则只是扩大 helper 面积 | helper-only linkability / same-user classifier；multiple-record attack proxy；syndrome-length vs GAR 曲线 |
| **architecture mismatch：现有模型缺少 fingerprint prior** | Week9F 线性 head 失败；Week9G 旧 embedding screen 失败；Week9I small-CNN 失败 | FingerNet、DeepPrint、Minutiae-guided ViT、IFViT 都显示：指纹匹配要想泛化，通常离不开对齐、纹线方向、细节点或 dense correspondence 先验 citeturn24academia2turn24academia0turn28academia0turn28academia1 | 不是“再训一个更大的 generic CNN”就会好，而是需要 fingerprint-native teacher / ROI / minutiae prior | teacher feasibility pilot：SourceAFIS score 与 holdout flip/FAR 的相关性；FingerNet pseudo-map 辅助 loss 的小样本试验 |

把这张表压缩成一句话，就是：**Week9C 已经证明“不是 decoder 问题”；Week9D–9I 接着证明“不是简单 head 问题，也不是简单更多数据 + small CNN 问题”；真正缺的是 fingerprint-native、system-specific、identity-generalizable stable representation。**

## 可行技术路线

下面给出四条路线，按**成本、风险、时间、可复现性**综合排序。我的建议不是只选一条，而是按照“**先做低成本诊断—再做主线训练—达不到阈值就止损**”的顺序推进。

### 我最推荐的新方法

我建议把主线方法明确命名为：

**指纹教师引导稳定码网络（Minutiae-Teacher Stable Code, MTSC）**

它不是简单的“再训练一个 CNN”，而是把你们当前最缺的几个东西一次性补齐：

1. **指纹教师 / 结构先验**：用 SourceAFIS 作为 pair-level teacher score / hard-negative miner；用 FingerNet 或近似 pseudo-label 作为 orientation / segmentation / minutiae prior。SourceAFIS 的工程优点在于 API 简单、透明度高、Apache 2.0 许可明确。citeturn6view0turn7view0  
2. **直接学 stable code，而不是先有连续 embedding 再后处理成 bit**：借鉴 BioDeepHash，让同一手指不同印象尽量落到同一稳定码，再叠量化与平衡约束。citeturn31view0  
3. **source-balanced / domain-consistent 训练**：显式区分 `current` 和 `db1`，用 source-balanced sampler 或 domain-adversarial loss 抑制 source shortcut。  
4. **离散头部要有 margin、entropy、decorrelation 约束**：避免继续出现“train 很稳、holdout 全崩”。  
5. **multi-enrollment reliability mask**：在 enrollment 时用 2–3 个样本估 bit reliability，只对稳定子码做最终 secure sketch / hash。  
6. **最终落到 cryptographic hash，而不是长期存可逆/可比对的原始二值码**：因为 deep fingerprint templates 即便比 minutiae 更抗黑盒重建，也不代表可以安全裸存。citeturn32view0

换句话说，MTSC 是把 Lahmidi 的“系统特定保护”、FingerNet/DeepPrint/IFViT 的“指纹先验”和 BioDeepHash 的“stable-code + final hash”拼成一条适合你们项目的路线。citeturn29view0turn24academia2turn24academia0turn28academia1turn31view0

### 路线对比

| 路线 | 核心思路 | 必要资源 | 预期收益 | 主要风险 | 验收门槛 | 时间估计 | 优先级 |
|---|---|---|---|---|---|---|---|
| **低成本路线：可靠 bit 掩码 + adaptive ECC + protected calibration** | 不改大模型，只在 Week9F/9I 导出的 code/score 上做可靠 bit 选择、erasure mask、tanh/log-reg/cohort 校准 | 现有 embeddings/score；CPU 即可 | 低成本澄清“calibration 与 per-user/global mask 还能挖出多少” | 天花板低，Week9C 已显示纯 ECC 路线受限 | `CV holdout_GAR` 至少提高到 `>0.23` 且 FAR 不高于 `0.023`；否则判定只是微调收益 | 2–4 天 | **P0，立刻做** |
| **主线路线：MTSC-lite** | SourceAFIS/FingerNet-style teacher + 直接 binary/stable-code 学习 + source-balanced training + final hash | 1 张 GPU；外部资产审批；expanded safe pool | 成功概率最高，因为最直接针对表示瓶颈 | 资产接入、代码许可核验、数据量仍有限 | 32-bit 下 `CV holdout_GAR >= 0.30 @ FAR<=0.023`，且 `diag_FAR<=0.04`；holdout flip 相比 Week9F 至少下降 20% | 1.5–3 周 | **P1，主推荐** |
| **研究路线：BioDeepHash-style direct stable code** | 不依赖 fingerprint teacher，直接按 stable-code / class-wise / quantization / XOR public string / final hash 训练 | 1 张 GPU；可自实现 | 和当前瓶颈最贴合，形式漂亮，论文价值也高 | 对 small-data 更敏感；没有 fingerprint prior 容易重复 Week9I | 若不超过 Week9F 至少 `+0.05` GAR 绝对值，就应停 | 1–2 周 | **P2，作为无资产备份** |
| **高风险路线：ViT / synthetic augmentation / IMPOSE 类方案** | 用更强 fingerprint embedding（ViT/IFViT）或 identity-consistent synthetic data 做增强 | 更多 GPU；外部代码/数据许可 | 上限高，尤其能处理 domain gap / pose / quality 问题 | 研究性强、实现重、数据/许可复杂 | 只有在 P1/P2 有正信号后才值得上 | 2–4 周以上 | **P3，远期探索** |

### 路线选择决策树

```mermaid
flowchart TD
    A[Week10 低成本审计\n可靠bit/校准/硬负样本] --> B{是否看到可迁移正信号\n或资产门控通过?}
    B -- 否 --> P[停止当前技术线\n转 failure-aware paper pack]
    B -- 是 --> C[Week11 MTSC-lite\nidentity-disjoint 5-fold CV]
    C --> D{32-bit 下\nCV holdout_GAR >= 0.30\n且 FAR <= 0.023 ?}
    D -- 否 --> P
    D -- 是 --> E[Week12\n可靠掩码 + 最终hash + leakage audit]
    E --> F{48-bit 下\nCV holdout_GAR >= 0.20\n且 diag_FAR <= 0.04 ?}
    F -- 否 --> P
    F -- 是 --> G[候选可进入 privacy audit 准备\nDB2 仍保持封存直到预注册]
```

## Week10–Week12 具体实验计划

这部分只给**优先路线**的可执行计划。整个计划都维持你们已经建立的安全规则：**只用 safe non-final identities；5-fold source-stratified identity-disjoint CV；DB1 final 只做 diagnostic；DB2 不访问；不根据 final/diagnostic 做模型选择。**

### Week10

| 实验 | 目的 | 数据协议 | 预注册指标 | 产物 | 预算 / 依赖 | 停止条件 |
|---|---|---|---|---|---|---|
| Reliability Mask Audit | 判断 per-bit/global/per-user 掩码到底还能挖出多少 | 只用 Week9F/9I 导出 embeddings / bitcodes；不重训 | `genuine flip`、`impostor flip`、`GAR/FAR@32/48/64`、wrong-key | `bit_reliability_audit.csv`、`mask_tradeoff.csv`、报告 | 1 人，1–2 天，CPU | 若 `GAR` 提升 `<0.02` 绝对值，则此路线只保留为辅助手段 |
| Protected Calibration Scan | 判断 calibration 是否还是主要杠杆 | 只用 non-final holdout 拟合；DB1 final replay-only | tanh/log-reg/z-score/cohort 下的 `GAR/FAR`、AUC、threshold replay 稳定性 | `calibration_scan.csv`、`threshold_replay.csv` | 1 人，1 天，CPU | 若所有方法都无法把 trustworthy baseline 提到 `>0.23 @ <=0.023`，则 calibration 退出主线 |
| Hard-Negative / Domain Drift Audit | 精确定位 false accepts 来自哪些 source/identity/quality 区域 | Week9F/9I/9H 的 split 与 embeddings | source-classifier AUC、top-1% impostor score 分层、per-identity error map | `hard_negative_audit.csv`、`source_auc.json`、错误案例清单 | 1 人，1–2 天，CPU | 若 drift 明显而无法被简单 reweight 缓解，则必须进入 teacher-guided route |

### Week11

| 实验 | 目的 | 数据协议 | 预注册指标 | 产物 | 预算 / 依赖 | 停止条件 |
|---|---|---|---|---|---|---|
| MTSC-lite training | 在 expanded safe pool 上验证“teacher + stable-code + domain consistency”能否真正击穿 Week9F | 85 identities / 1680 rows；5-fold identity-disjoint；source-balanced sampler | `CV holdout_GAR/FAR@32/48/64`、`holdout genuine flip`、wrong-key、diag FAR | fold checkpoints、`cv_eval.csv`、`bit_stability_by_fold.csv`、`week11_decision.json` | 1 人，4–6 天，1 GPU；SourceAFIS 必需，FingerNet 可选 | 如果最佳模型未超过 Week9F 至少 `+0.05` GAR 绝对值，且 holdout flip 未下降 20%，则停线 |
| Teacher feasibility ablation | 分离 SourceAFIS teacher 与 Minutiae prior 的净收益 | 同上 | teacher/no-teacher 的增益差 | `teacher_ablation.csv` | 同上 | 若 teacher 完全无收益，说明要么资产不适配，要么 safe pool 仍太小 |

### Week12

| 实验 | 目的 | 数据协议 | 预注册指标 | 产物 | 预算 / 依赖 | 停止条件 |
|---|---|---|---|---|---|---|
| Reliability-masked final template | 在 Week11 最优表征上完成 secure-template 收口 | 非 final holdout 选择；DB1 final 诊断 | `GAR/FAR@32/48/64`、wrong-key、no-key、diag FAR、helper leakage proxy | `secure_template_eval.csv`、`helper_leakage_proxy.json` | 1 人，2–3 天，1 GPU/CPU 混合 | 若 48-bit 下达不到 `GAR>=0.20 @ FAR<=0.023`，不进 privacy audit |
| Privacy audit lite | 检查 helper-only / multi-record 风险是否明显 | strict diagnostic-only | helper-only linkability AUC、多记录攻击 proxy、cross-key helper correlation | `privacy_lite_audit.md`、`week12_decision.json` | 1 人，1–2 天 | 任一 leakage proxy 异常则停止，不开 DB2 |

### 预算、人力、时间与依赖对比

| 候选 | 人力 | GPU 预算 | 外部资产 / 许可依赖 | 可复现性 | 备注 |
|---|---:|---:|---|---|---|
| Week10 审计三件套 | 1 人 | 0 | 无 | 很高 | 应立即执行 |
| MTSC-lite | 1 人 | 3–5 GPU-days | SourceAFIS（低风险 Apache 2.0）；FingerNet/其他教师代码需核验 | 中高 | 最值得投入 |
| BioDeepHash-style direct stable code | 1 人 | 4–6 GPU-days | 无外部资产也可做 | 中 | 作为 teacher 不可用时的备选 |
| ViT / synthetic augmentation | 1–2 人 | 6–10+ GPU-days | 代码/权重/数据许可复杂 | 中低 | 仅在主线有正信号时再考虑 |

## 安全、合规与可重复性注意事项

当前还**不能**做 privacy audit、freeze 或 DB2。这个结论不仅来自你们自己的 Week9E–9I，也符合外部文献：当 helper/ECC 还背负大量表示噪声时，secure sketch/fuzzy commitment 可能在多记录、多使用或白盒场景下泄露比想象中更多的信息。citeturn25academia0turn12academia1turn42academia2turn25academia4

### helper-data leakage 应该怎么评估

我建议至少做四个层次的 proxy，而不是只看 wrong-key/no-key：

| 评估项 | 最低做法 | 为什么必须做 |
|---|---|---|
| helper-only linkability | 仅用 helper / syndrome / mask 元数据训练 same-user vs different-user 分类器，报告 AUC | 检查 helper 自身是否可被跨系统/跨 key 关联 |
| multi-record attack proxy | 同一身份不同 key / 不同 enrollment 生成多份记录，检查是否能缩小候选位码空间 | 对应 record multiplicity / renewability 风险 |
| entropy accounting | 用 `code length - helper length - mask overhead` 给保守下界，再联合 bit balance / correlation 做更现实估计 | wrong-key=0 不等于熵足够 |
| cross-key correlation | 计算不同 application string / key 下 same-user helper 的相关性与匹配性 | 检查 revocability / unlinkability 是否真实成立 |

这些 proxy 不等同于正式证明，但在进入 privacy audit 前是必要门槛。理论上，secure sketch / fuzzy commitment 的 `P_FA/P_FR/泄露/复用性` 是互相耦合的；工程上，多记录场景尤其危险。citeturn15academia0turn25academia0turn42academia2

### DB1 final 与 DB2 的使用规则

这里建议把你们已经执行得很好的规则，固化成书面 protocol：

1. **DB1 final 始终 diagnostic-only**。  
   不能用于训练、早停、threshold fitting、bit selection、mask selection、模型选择。  
2. **DB2 继续封存**。  
   只有在 Week11/12 达到预注册门槛、并完成 helper leakage lite audit 后，才允许进入 DB2 gate。  
3. **所有选择必须基于 expanded safe non-final identity-disjoint CV holdout**。  
4. **固定 seeds、保存 split manifest、导出每折 embeddings 与 code**，保证 Week10–Week12 可复验。  

### 许可证与资产风险

当前外部资产里，**SourceAFIS 是最干净、最容易引入的**：官方文档明确写出 Java 版本源与二进制都在 **Apache License 2.0** 下发布，而且支持算法透明度输出。citeturn7view0turn6view0

至于 FingerNet、DeepPrint、IFViT、BioDeepHash、IMPOSE 等研究资产，本轮检索得到的状态更复杂：

- FingerNet：论文明确提到代码公开，但本轮未拿到可复核的官方许可证页面，因此**可以做研究参考，不应在未核验许可前直接纳入可发布代码树**。citeturn24academia2  
- DeepPrint：论文来源清晰，但本轮未从原始论文页取得官方代码/权重许可证信息，因此更现实的做法是把它当作**结构启发或重实现目标**。citeturn24academia0  
- IFViT / Minutiae-guided ViT：有很强方法价值，但代码和许可证同样需要单独核验。citeturn28academia0turn28academia1  
- `pyfing`：你们前面讨论过它，但本轮没有检到足够高置信的官方权威入口，因此我不建议在未完成资产门控前把它当作主路线依赖。  

## 最终建议

如果把成本、时间、成功概率放在一起权衡，我的最终建议非常明确：

**先做一轮 Week10 的低成本审计，再把资源集中到一条新的、fingerprint-native、teacher-guided stable-code 主线；如果这条主线在 identity-disjoint CV 上仍不能显著超过 Week9F，就应正式停止当前 technical line，转向 failure-aware paper pack。**

更具体地说：

- **不应继续的路线**：  
  `frozen A2 + linear head`、`已有 Week7A embedding 筛选`、`small-CNN from safe pool`、`继续堆 decoder/majority/ECC`。  
- **应立即执行的路线**：  
  先做 Week10 的三件低成本动作，尽快确认“可挖掘上限”和“真正错误分布”；如果还看到正信号，再进 MTSC-lite。  
- **主方法推荐**：  
  把下一条训练线定义成 **MTSC-lite**：`fingerprint-native teacher/ROI prior + straight-through binary/stable-code head + source-balanced/domain-consistent training + enrollment-side reliability mask + final cryptographic hash`。  
- **止损点**：  
  如果 Week11 末仍不能在 **32-bit 下达到 `CV holdout_GAR >= 0.30 @ FAR<=0.023`**，或者至少相对 Week9F **提升 `+0.05` GAR 绝对值且 holdout flip 下降 20%**，那就应该停止当前 secure-template 技术线。  

### 可马上执行的三件低成本动作

下面给的是**建议新建脚本**的命令范式与伪代码。脚本名称可以按你们自己的目录规范调整，但建议保留 Week10A/B/C 结构。

#### 可靠 bit 掩码审计

```bash
python tools/bit_reliability_audit.py \
  --week9f-dir newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1 \
  --week9i-dir newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1 \
  --policies stable_topk balanced_stable_topk diverse_stable_topk per_user_mask \
  --k-list 128 192 256 384 512 768 \
  --security-bits 32 48 64 \
  --out newtry/KOST-CTM-Week10A-ReliabilityMaskAudit-v1
```

伪代码核心：

```python
for bit in range(num_bits):
    fg = mean(code_a[:, bit] != code_b[:, bit] for genuine_pairs)
    fi = mean(code_a[:, bit] != code_b[:, bit] for impostor_pairs)
    bal = abs(mean(all_codes[:, bit]) - 0.5)
    drift = abs(mean(current_codes[:, bit]) - mean(db1_codes[:, bit]))
    corr = mean(abs(corrcoef(all_codes[:, bit], all_codes[:, j])) for j != bit)
    score = fg + 0.5 * bal + 0.5 * drift + 0.25 * corr - 0.25 * fi
select lowest-score bits as global reliable subset
# 可选：enrollment-side per-user reliability，需多 impressions 估计
replay decoder on masked/erased bits and report GAR/FAR/wrong-key
```

**继续条件**：在不提高 FAR 的前提下，把 Week9F 的 `0.2033` 提到 `>0.23`，或把 holdout genuine flip 降低至少 `10%`。否则说明“掩码路线”只能做辅助，不能当主线。

#### 受保护分数校准扫描

```bash
python tools/protected_score_calibration_scan.py \
  --week9f-score-csv newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1/results/cv_eval_summary.csv \
  --week9i-score-csv newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1/results/cv_secure_template_eval.csv \
  --methods tanh zscore logistic cohort \
  --selection-split expanded_safe_holdout \
  --diagnostic-split db1_final_diagnostic \
  --far-guard 0.023 \
  --out newtry/KOST-CTM-Week10B-CalibrationScan-v1
```

伪代码核心：

```python
# 只在 non-final holdout 上拟合
calibrators = {
    "tanh": fit_tanh(dev_scores, dev_labels),
    "zscore": fit_z_norm(dev_scores, by_domain=True),
    "logistic": fit_logistic_regression(dev_scores, dev_labels),
    "cohort": fit_cohort_norm(dev_scores, cohort_scores)
}
for name, cal in calibrators.items():
    scores_val = cal.transform(holdout_scores)
    thr = choose_threshold(scores_val, holdout_labels, far_guard=0.023)
    replay_on_holdout_and_db1_final(scores_val, thr)
```

**继续条件**：如果任何方法都不能把 trustworthy baseline 提高到 `>0.23 @ FAR<=0.023`，那 calibration 不是主杠杆；后续只保留为配角，不要再把主要时间花在阈值上。

#### hard-negative 与 domain-drift drill-down

```bash
python tools/domain_shift_hard_negative_audit.py \
  --split-dir newtry/KOST-CTM-Week9H-DataExpansionAudit-v1/results \
  --week9f-dir newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1 \
  --week9i-dir newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1 \
  --top-impostor-frac 0.01 \
  --out newtry/KOST-CTM-Week10C-HardNegativeAudit-v1
```

伪代码核心：

```python
# 1) source drift
auc = train_source_classifier(embeddings, labels=(source == "current"))
# 2) top false accepts
hard_neg = select_top_impostor_scores(scores, frac=0.01)
summarize_by = ["current-current", "current-db1", "db1-db1", "identity", "fold"]
# 3) nearest-neighbor collapse
for probe in probes:
    nn = nearest_neighbors(probe_embedding, gallery_embeddings)
    inspect whether errors cluster by source / quality / ridge pattern
```

**继续条件**：如果错误强烈集中在跨 source 对上，且 source classifier AUC 明显高于随机，那么 Week11 必须把 `domain-consistency / source-balanced sampling / teacher alignment` 作为硬性组成部分；这正是 MTSC-lite 的理由。

### 一页版结论

**你们已经把“这条坑道里没有矿”的地方挖得很清楚了。**  
Week9C 证明不是 ECC；Week9F 证明不是 linear head；Week9G 证明不是旧 embedding 筛选；Week9I 证明不是更多数据后再训一个 small-CNN。剩下的最合理方向，只能是：

1. **先把 holdout same-finger bit flip 压下去**；  
2. **靠 fingerprint-native prior / teacher 解决 identity-disjoint 泛化**；  
3. **再用 final cryptographic hash 收口，而不是幻想 decoder 会替你解决表示问题。**

如果 Week10 的三个低成本动作看不到正信号，就不要再把时间投到当前技术线；如果看到了，就把资源集中到 **MTSC-lite**，并在 Week11 用 identity-disjoint 5-fold CV 做一次干净、预注册的生死判定。