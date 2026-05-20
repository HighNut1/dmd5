# CTM-Aware Binary Retrain v2 Report

## 1. 目的

v2 是 CTM-aware v1 后的 hard-pair / tail-aware 改进，不是扩大训练。核心目标是解决 v1 中 selected-bit

 quality 提升但 weighted Hamming gap 没提升的问题。

## 2. v1 问题回顾

v1 的 CTM mask/weights 可用，pair loss active ratio=1，best 为 C3_ctm_gap_light / batch10，并出现 deploy candidate。但 v1 weighted Hamming gap 没提升，且 frozen CTM EER 未超过 V3 margin refinement。

## 3. v2 方法

v2 使用 hard genuine、hard impostor、tail-aware gap、top-K sensitivity 和 high-confidence preserve。训练仍是短程小步，不做 multi-key mask ensemble，不做 memory bank，也不新增复杂模型结构。

## 4. R0 / Z0 门禁

R0 reproduced=True，Z0 reproduced=True。R0 gate=0.07816091954022988，allpairs=0.0927801724137931，overlap=0.056689453124999956，frozen CTM=0.07289326765188835，unknown=0.0，revocation=0.4090270671248436。

## 5. Hard pair mining 是否生效

hard_pair_mining_active=True，pair_loss_active_ratio_mean=1.0。best hard_genuine_mean=0.31045466661453247，hard_impostor_mean=0.452994704246521，genuine_p90=0.32588285207748413，impostor_p10=0.4345782995223999，tail_gap=0.10869544744491577。首条 trace tail_gap=0.12411966919898987，末条 trace tail_gap=0.14150470495224，tail_gap_improved=True。

## 6. Weighted Hamming gap 是否改善

R0 weighted_hamming_gap=0.28913826828261524，selected_bit_quality_gap=0.43661274332468797。best weighted_hamming_gap=0.28915166756225297，selected_bit_quality_gap=0.4366169945273634。weighted_hamming_gap_improved=True，selected_bit_quality_improved=True。

## 7. Protected-template 性能

best frozen CTM EER=0.07283743842364532，recomputed CTM EER=0.07274384236453202，unknown-key EER=0.0，fixed unknown FAR=nan，revocation=0.4090251928567886。

## 8. Raw binary geometry 是否被破坏

best gate=0.07832512315270936，all-pairs=0.09281609195402299，overlap=0.0576171875，bit_flip=0.00016276041666666666，high_conf_flip=0.0。preserve best bit_flip=0.00011393229166666667，no-preserve best bit_flip=0.00012613932291666668，preservation_needed=True。

## 9. 与 V1 / V3 对比

exceeds_ctm_aware_v1=True，exceeds_v3_margin_refinement=False。若未超过但 weighted gap 或 selected quality 有明确进步，可作为 CTM-Aware-v3 的依据。

## 10. Candidate selection

best candidate=H5_tail_gap_no_preserve_diagnostic / batch8，role=safe_tail_gap_improvement。strong=False，deploy=False，safe_tail_gap_improvement=True。

## 11. 结论

recommend_ctm_aware_v3=True，recommend_stop_ctm_aware=False，recommend_try_multikey_or_memorybank=False，recommend_integrate_to_paper_analysis=True。

skipped / failed items:
- none
