# CTM-chaotic/C: confidence gate only

This directory contains the C experiment for chaos / reliability confidence gates.

Mode line:

```text
CTM-CHAOTIC-C MODE: confidence gate only; raw embedding and raw binary will not be modified.
```

## Scope

- No training.
- No raw embedding changes.
- No raw binary changes.
- No KC-NCT / KeyEncoder / NeuralChaosBlock.
- Selected-bit logic is fixed to `S0_random_selector`, `S1_A_best_selector`, and `S2_B_best_selector`.
- C only changes the confidence used by CTM weighted distance.

No-gate baselines use the B-compatible full-vector mean-normalized confidence path so that B-best is reproduced. Real C gates multiply selected `abs(raw_embedding)` confidence and then mean-normalize per sample over selected bits.

## Files

- `run_ctm_chaotic_C.py`: main experiment runner.
- `chaos_sequence_utils.py`: copied from A/B for stable chaos sequences.
- `confidence_selector_utils.py`: copied from B for B-best selected-bit reproduction.
- `confidence_gate_utils.py`: C gate implementation.
- `configs/ctm_chaotic_C_config.json`: run configuration.
- `results/ctm_chaotic_C_summary.csv`: per-setting summary rows.
- `results/ctm_chaotic_C_summary.json`: full structured summary.
- `results/ctm_chaotic_C_aggregate.csv`: grouped aggregate results.
- `results/ctm_chaotic_C_aggregate.json`: aggregate JSON.

## Run

```bash
python run_ctm_chaotic_C.py
```

The completed run used the priority grid:

- `S2_B_best_selector`: complete C0/C1/C2/C3 grid.
- `S0_random_selector` and `S1_A_best_selector`: C0/C1 plus a small C3 diagnostic subset.
- C4 confidence-power sensitivity: skipped and recorded in JSON.

Use `--full-aux` to also run the full S0/S1 C2/C3 auxiliary grids.

## Main Result

No-gate reproduction:

- Random core mean: `0.079351`
- A-best core mean: `0.077533`
- B-best core mean: `0.073083`
- B-best large_30: `0.073082`

Best C candidate:

- selector: `S2_B_best_selector`
- gate: `hybrid_gate`
- mode: `multiplicative`
- reliability: `hybrid_conf_var`
- gate_strength: `0.10`
- beta: `0.05`
- core mean stolen-key EER: `0.073108`
- large_30 stolen-key EER: `0.072994`
- unknown-key mean: `0.000025`
- revocation unlinkability mean: `0.416876`

This candidate improves large_30 but does not improve core mean over B-best, so it is not a guardrail-passing C replacement.

## Recommendation

Do not replace B-best with C. Keep the current main scheme:

`iter2_mix_embedding + confidence-aware Chebyshev selector + confidence_median + rank_fusion + eta=0.05`

C is useful diagnostically: mild multiplicative hybrid gates can preserve unknown/revocation and sometimes improve individual seed windows, but the aggregate core mean does not beat B-best.
