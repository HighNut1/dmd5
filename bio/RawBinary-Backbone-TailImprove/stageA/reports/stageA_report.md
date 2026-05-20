# RawBinary-Backbone-TailImprove Stage A Report

## 1. 目的

本阶段只做 baseline reproduction、评估适配器重建和训练资源审计，不做 tail-aware loss，不改模型结构，不改 Final D4，不写旧目录。

## 2. 输入资源

- train embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- Final D4 frozen config/results/audit: 由 stageA 只读读取并在本目录内重建评估
- 训练资源审计结果: training_resources_found=`True`

- `likely_train_script`: /root/autodl-tmp/cui/bio/models/train.py
- `likely_main_checkpoint`: /root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth
- `likely_dataset_root`: /root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train
- model: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/chaos_nn/__init__.py`
- model: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/chaos_nn/chaotic_transform_model.py`
- model: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/chaos_nn/key_encoder.py`
- model: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/chaos_nn/losses.py`
- model: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/chaos_nn/lyapunov.py`
- dataset: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/pipeline/mine_protocol_hard_pairs.py`
- dataset: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/train/train_protocol_hardmine.py`
- dataset: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/data/dataset.py`
- dataset: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/data/pair_sampler.py`
- dataset: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/data/protocol.py`

## 3. Full1024 复现

- gate EER: 0.078160919540，target=0.078160919540，reproduced=`True`
- all-pairs EER: 0.092780172414，target=0.092780172414，reproduced=`True`
- overlap_proxy: 0.056689453125
- genuine/impostor gap: gate=0.206103114737，all-pairs=0.205681290650

## 4. Final D4 复现

- frozen D4 large_100 stolen-key EER: 0.072893267652，target=0.072893267652，reproduced=`True`
- recomputed D4 large_100 stolen-key EER: 0.072893267652
- unknown-key EER: frozen=0.000000000000，recomputed=0.000000000000
- revocation: frozen=0.409027067125，recomputed=0.409027067125

## 5. Per-bit 质量

- per-bit 文件已输出到 `results/per_bit_quality.csv`
- train/test 都包含 `near_zero_ratio_010`、`genuine_flip_rate`、`impostor_diff_rate` 和 `quality_gap`
- 这些指标可直接作为 Stage B tail-aware loss 设计的参考基线

## 6. 训练资源审计

- training_resources_found=`True`
- likely_train_script=`/root/autodl-tmp/cui/bio/models/train.py`
- likely_main_checkpoint=`/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth`
- likely_dataset_root=`/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train`
- import 风险: models/train.py writes checkpoints to /root/autodl-tmp/cui/bio/checkpoints by default, so it should not be run directly for Stage A.; dataProject/dataset.py hardcodes FVC2004enhance train and FVC2004core test paths and uses its own DataLoader settings.; chaotic_system_cui_3_v2_KC-NCT-improve train scripts are for KC-NCT protected-template training, not the raw backbone baseline.; A safe smoke test should wrap the original backbone model and loss locally inside stageA while reading old resources in read-only mode.

## 7. Train-smoke

train-smoke 成功，运行了 20 个 batch，loss 从 9.562749 到 4.130665，smoke full1024 EER 为 0.231527093596。

## 8. Stage B 准备情况

- eval_loop_ready=`True`
- training_resources_found=`True`
- stageB_ready=`True`
- blocking_reasons=`[]`

## 9. 结论

Stage A 通过，可以进入 Stage B。
