# Quality-Aware MultiMask CTM v1

This directory contains a training-free CTM-layer experiment.

- No model training.
- No backbone or hash-head modification.
- No z_prebinary, z_global, or hard-binary modification.
- All generated files stay under this v1 directory.

The idea is to replace one selected mask and one CTM template with multiple quality-aware, complementary masks. Each mask builds an independent CTM sub-template, produces a distance, and the final score is fused at score level.

Inputs:

- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze`

Run:

```bash
cd /root/autodl-tmp/cui/bio/Quality-Aware-MultiMask-CTM/v1
PYTHONDONTWRITEBYTECODE=1 python run_quality_aware_multimask_ctm_v1.py
```

Main outputs are under `results/`, plots under `plots/`, and the final report is `reports/quality_aware_multimask_ctm_v1_report.md`.
