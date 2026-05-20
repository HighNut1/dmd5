# CTM-chaotic/B

This directory contains the B experiment: confidence-aware chaos CTM bit selection.

Mode line:

```text
CTM-CHAOTIC-B MODE: confidence-aware chaos bit selection only; raw embedding and raw binary will not be modified.
```

Scope:

- Raw embedding is read-only.
- Raw binary remains `embedding >= 0`.
- Weighted CTM distance still uses `abs(raw_embedding)` with per-sample mean normalization and `confidence_power=2.0`.
- B only changes `selected_bits`.
- No model training, KC-NCT, KeyEncoder, NeuralChaosBlock, confidence gate, or trainable chaos block is used.

Diagnostic reliability note:

The confidence-aware selector computes global bit reliability from the evaluation embedding set. This is a diagnostic setting for comparing selectors, not a train-time deployment protocol. The reliability score is global per bit and never depends on an enrollment/probe sample path or image index. Enrollment and probe for the same `user_id`, `ctm_seed`, `seed_prefix`, and selector parameters therefore use identical selected bit indices.

Files:

- `run_ctm_chaotic_B.py`: main experiment runner.
- `chaos_sequence_utils.py`: copied from A/A-stability to keep A-best behavior reproducible.
- `confidence_selector_utils.py`: confidence-only and confidence-aware chaos bit selection utilities.
- `configs/ctm_chaotic_B_config.json`: serialized run configuration.
- `results/ctm_chaotic_B_summary.csv`: per-setting results.
- `results/ctm_chaotic_B_summary.json`: full JSON summary and decision flags.
- `results/ctm_chaotic_B_aggregate.csv`: grouped aggregate metrics.
- `results/ctm_chaotic_B_aggregate.json`: aggregate JSON.

Run:

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/B/run_ctm_chaotic_B.py
```

Optional:

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/B/run_ctm_chaotic_B.py --large-50
```

The default run covers all requested core windows and `large_30`; `large_50` is optional because the B grid is larger than A-stability.

Completed run findings:

- Rows evaluated: 785 summary rows and 471 aggregate rows.
- iter2 reproduction:
  - random `window_0_9` stolen-key EER: `0.078391`
  - PRNG `core_window` mean stolen-key EER: `0.078937`
  - A-best Chebyshev `window_0_9` stolen-key EER: `0.075123`
- Best raw confidence+chaos stolen-key result used `bit_variance + rank_fusion + eta=0.02`, with core mean `0.071195` and large_30 `0.071270`, but it degraded unknown-key/revocation diagnostics and is not the deployable recommendation.
- Best guardrail-passing B candidate:
  - base: `iter2_mix_embedding`
  - selector: confidence-aware Chebyshev
  - reliability: `confidence_median`
  - combine mode: `rank_fusion`
  - eta: `0.05`
  - order: `5`
  - burn-in: `100`
  - core mean stolen-key EER: `0.073083`
  - large_30 stolen-key EER: `0.073082`
  - unknown-key mean: `0.000033`
  - revocation unlinkability mean: `0.416144`
- Confidence-only `confidence_median` has the lowest stolen-key EER (`0.070115`) but fails key/revocation diagnostics (`unknown_key_eer=0.070115`, revocation unlinkability `0.0`), so it is a diagnostic finding rather than a deployable CTM selector.
- Decision: B improves over A-best as a guardrail-passing main candidate, but the gain is reliability-dominant; continue C to test whether reliability can be used more safely.
