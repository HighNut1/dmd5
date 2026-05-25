# Fresh Validation Protocol

Protocol ID: `P0_local_unused_fresh`

Status: pre-registered and not run.

Fresh protocol available: true

External data required: false

## Frozen Method

- method: KOST-KG-H2-zNorm-T11
- candidate: H2_KG_shuffle_q8
- score variant: z_norm
- threshold protocol: T11 target FAR 0.010
- threshold: -2.097459635896624

## Dataset

- dataset_id: FVC2002_DB1
- path: data/processed/FVC2002/DB1_A
- selection rule: First clearly unused local candidate by fixed priority, then path lexicographic order.
- performance-based selection: false

## Split Policy

- Use train/calibration/validation/final or calibration/validation/final depending on data availability.
- Prefer subject/finger-disjoint splits; if infeasible, use impression-disjoint splits with an explicit caveat.
- Generate and hash the split before any matching or evaluation.
- Never use the final split for threshold/config/candidate/cohort selection.

## Threshold Policy

- z_norm cohort: calibration+validation only.
- T11 threshold: calibration+validation impostor-tail target FAR 0.010.
- No post-hoc threshold adjustment after seeing fresh/final results.

## Metrics

- reference EER
- allpairs
- FAR/FRR at frozen threshold
- balanced error
- unknown-key
- stolen-key
- revocation
- leakage no-key NN
- bootstrap CI
- subgroup stability

## Baselines

- H1 Final-D4
- G2 oracle
- KOST v1 H2
- KOST-KG-H2-zNorm-T11
- QCTF-SystemB best if resources available
- KSP-CTM best if resources available
- BioHashing/random projection baseline if implemented later

## No Tuning

No new candidates, threshold adjustment, fresh-final feedback, or selective failure hiding is permitted. All failures must be reported.
