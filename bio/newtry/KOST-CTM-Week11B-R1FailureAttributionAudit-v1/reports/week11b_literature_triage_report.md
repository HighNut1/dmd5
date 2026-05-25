# Week11B Literature Triage Report

## Scope
- literature_search_scope: targeted_failure_mode_only
- This is targeted failure-mode triage, not a broad related-work survey.
- Literature is supporting evidence only, not validation.

## biometric hashing / template protection similarity leakage

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| BioDeepHash: A Deep Learning Approach to Biometric Template Protection | Genuine flip reduction exists but impostor flip/entropy is unsafe. | Keep stable-code goal, but add explicit impostor/security-aware constraints. | medium | https://arxiv.org/abs/2408.03704 |
| Deep Secure Quantization: On Secure Biometric Hashing Against Similarity-Based Attacks | R1 protected/block scores shift upward for impostors. | Audit protected-space similarity during training, not only raw bit stability. | medium | https://www.sciencedirect.com/science/article/abs/pii/S0165168418302974 |
| Fuzzy Commitments Offer Insufficient Protection to Biometric Templates Produced by Deep Learning | R1 bit entropy/effective-rank falls or protected-space impostor similarity rises. | Fix code entropy/separation before any helper consideration. | high | https://arxiv.org/abs/2003.04487 |

## bit balance, entropy, decorrelation, anti-collapse hashing

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| Deep Polarized Network for Supervised Learning of Accurate Binary Hashing Codes | Near-constant bits or weak margin appears together with FAR increase. | Retune L_q jointly with stronger impostor/decorrelation constraints. | medium | https://www.ijcai.org/proceedings/2020/115 |
| Deep Cauchy Hashing for Hamming Space Retrieval | Bit-level improvement coexists with worse block accept distribution. | Consider a Hamming/block-aware impostor surrogate instead of pure soft correlation. | medium | https://openaccess.thecvf.com/content_cvpr_2018/html/Cao_Deep_Cauchy_Hashing_CVPR_2018_paper.html |
| HashNet: Deep Learning to Hash by Continuation | Loss diagnostic shows same-loss dominance plus FAR growth. | Reweight pair objectives and schedule binarization more carefully. | medium | https://openaccess.thecvf.com/content_ICCV_2017/html/Cao_HashNet_Deep_Learning_ICCV_2017_paper.html |

## block-level or security-aware training objective ideas

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| AuthNet: Constrained Biometric Authentication and Presentation Attack Detection | FAR explosion is confirmed while security gates remain key-separated. | Introduce FAR-aware/block-level surrogate as a constraint, not a calibration module. | medium | https://openaccess.thecvf.com/content_cvpr_2018_workshops/w13/html/George_AuthNet_Constrained_Biometric_CVPR_2018_paper.html |
| Focal Loss for Dense Object Detection | False accepts concentrate in hard identities and L_imp remains weak. | Use a focal-style impostor/block surrogate for R1b, not full R2. | low | https://openaccess.thecvf.com/content_ICCV_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html |

## deep supervised hashing trivial solution / high bit correlation

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| On Trivial Solution and High Correlation Problems in Deep Supervised Hashing | R1 mean_abs_offdiag_correlation rises or effective_rank drops versus R0. | Strengthen bit decorrelation/effective-rank regularization before adding new branches. | high | https://ojs.aaai.org/index.php/AAAI/article/view/11855 |
| Deep Supervised Discrete Hashing | R1 bit balance, entropy, or correlation worsens versus R0. | Use discrete-code constraints as guardrails around STE/tanh head training. | medium | https://papers.nips.cc/paper_files/paper/2017/hash/91ad15e8d2dd83b1b1e91d4e1f3f2460-Abstract.html |

## hard-negative mining and false-accept constrained metric learning

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| Deep Adversarial Metric Learning | R0_reject_R1_accept pairs overlap Week10C hard-negative identities. | Use safer hard-impostor sampling within R1 only if concentration is confirmed. | high | https://openaccess.thecvf.com/content_cvpr_2018/html/Duan_Deep_Adversarial_Metric_CVPR_2018_paper.html |
| Sampling Matters in Deep Embedding Learning | Training loss diagnostic shows weak L_imp while holdout hard negatives fail. | Replace random impostor sampling with constrained distance/score-aware sampling. | high | https://openaccess.thecvf.com/content_ICCV_2017/html/Wu_Sampling_Matters_in_ICCV_2017_paper.html |

## pairwise geometry preserving distillation / relational distillation

| paper | evidence required | R1b implication | priority | source |
| --- | --- | --- | --- | --- |
| Relational Knowledge Distillation | A2/R0 pairwise impostor geometry drifts strongly in R1 false accepts. | Add pairwise A2 geometry preserve for same/impostor/hard-negative pairs. | high | https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html |
| Similarity-Preserving Knowledge Distillation | R1 accepted impostor cosine rises versus R0/A2 anchor geometry. | Use pairwise similarity preservation on fold train/calibration pairs. | medium | https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html |

