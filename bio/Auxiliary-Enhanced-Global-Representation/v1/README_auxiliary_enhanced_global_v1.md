# Auxiliary-Enhanced Global Representation v1

This directory contains a training-time auxiliary learning experiment for the global representation branch.

It is not fusion v2. Local patches and the CTM auxiliary head are used only during training and diagnostics. The deployment path is always:

```text
z_global -> hard_global = sign(z_global) -> CTM
```

No fused, local, or CTM-auxiliary output is promoted as a deploy candidate because the previous fused fusion run showed high bit-flip instability.

## Inputs

- Aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- Baseline embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6`
- CTM resources: `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze`
- Real images: paths referenced by the baseline embedding files, with the configured dataset candidates used for audit.

## Outputs

All scripts, checkpoints, embeddings, cache, CSV, JSON, plots, and reports are written under this directory only.

## Run

```bash
cd /root/autodl-tmp/cui/bio/Auxiliary-Enhanced-Global-Representation/v1
PYTHONDONTWRITEBYTECODE=1 python run_auxiliary_enhanced_global_v1.py
```
