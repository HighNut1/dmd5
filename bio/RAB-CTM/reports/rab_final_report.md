# RAB-CTM Final Report

## Motivation

The current Final-D4 line relies on one single global hard-binary template. RAB-CTM tests whether the global 1024-bit code can be reorganized into local block templates, then fused through reliability-gated quorum logic so that one weak global score is not the only decision surface.

## Why Single-Global-Code Bottlenecks

Single-global CTM has to trade stolen-key EER, unknown-key separation, revocation unlinkability, all-pairs behavior, and mask overlap in one mask/score design. Once the selected global bits saturate, more mask tuning mostly shifts errors instead of creating new evidence.

## What Was Run

- RAB-v0: no-training block complementarity diagnostic over 16 contiguous 64-bit block proxies.
- RAB-v1: trained 16x64 block-wise binary template with shared local head and block-wise CTM.
- RAB-v2: trained reliability proxy branch and evaluated average/reliability/quorum fusion.
- RAB-v3: added per-block sub-key permutation, selected-bit masking, and XOR protection.
- RAB-v4 block-wise NCT was not implemented in this round.

## Baseline Comparison

- Final-D4 reference stolen-key EER: 0.07289326765188835
- Best RAB EER: 0.06592775041050902
- Best version/fusion: RAB-v0 / global+best_multi_region
- Reached 0.0718: True
- Reached 0.0710: True
- Reached 0.0700: True

## Security Guardrails

- unknown-key EER: 0.031773399014778325
- revocation unlinkability proxy: 0.15239956974983215
- deploy_candidate: False

## Error Movement

- corrected_FA_count: 21
- corrected_FR_count: 0
- new_FA_count: 41
- new_FR_count: 2

## RAB-v4 Judgment

Block-wise NCT is not recommended as the immediate next step unless v2/v3 jointly pass the EER and security guardrails. The safer continuation is region alignment and reliability calibration first; if NCT is revisited, use light keyed projection on low-reliability blocks rather than full Neural Chaos Transform on every block.

## Final Summary

deploy_candidate: False
recommend_rab_v4_nct: False
recommend_continue_rab: True
recommend_region_alignment: True
stop_reason: security/performance guardrails not jointly satisfied; keep as diagnostic and improve region alignment/reliability.
