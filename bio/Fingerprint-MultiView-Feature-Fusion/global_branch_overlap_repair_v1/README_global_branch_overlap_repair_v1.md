# Global Branch Overlap Repair v1

This directory contains an ultra-light checkpoint-level repair experiment for the global branch from `global_branch_replication_v2`.

It is not fusion v2. It does not promote fused/local outputs. The only deploy candidate path is `z_global -> hard_global -> CTM`.

## Inputs

- Main start checkpoint: `R1_F4_exact_replication_seed20260520_epoch3.5.pth`
- Auxiliary starts: epoch2.5 and epoch4 from the same replication run
- R0 baseline embeddings
- Real fingerprint images from the processed FVC2004 paths
- Final-D4 CTM resources for guarded evaluation

## Outputs

All checkpoints, embeddings, CSV/JSON, plots, and reports are written under this directory only.

## Run

```bash
cd /root/autodl-tmp/cui/bio/Fingerprint-MultiView-Feature-Fusion/global_branch_overlap_repair_v1
PYTHONDONTWRITEBYTECODE=1 python run_global_branch_overlap_repair_v1.py
```
