# Paper Results Summary

## 1. Final Candidate

Final D4 is `D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100`.

It uses a hard binary template, train-only confidence + genuine stability reliability, `stable_fixed_rank`, a Chebyshev chaotic CTM selector, and confidence-weighted Hamming.

## 2. Main Result

Final D4 achieves `large_100` stolen-key EER = `0.072893`, unknown-key EER = `0.0`, revocation = `0.409033`.

## 3. Improvement

vs random baseline: `-0.006458128078817724`

vs PRNG: `-0.006043513957307053`

vs A-best: `-0.0051740558292282385`

vs train confidence_mean: `-0.003059113300492605`

vs R7: `-0.0010903119868637123`

## 4. KC-NCT Retest

KC-NCT not kept as main scheme.

## 5. Chaos and Reliability Ablation

Pure chaos helps, train-only reliability helps more, and the D4 refined candidate is the final result source for paper tables.

## 6. RankFusion Fix

Hidden index bias was removed; Final D4 does not use bit-index tie-break.

## 7. Binarization Ablation

Continuous and soft are better for full recognition, but D4 hard-binary CTM is best for the protected-template scenario.

## 8. Security Metrics

Unknown-key and revocation guardrails passed.

## 9. Limitations

Improvement is stable but not a magnitude-level breakthrough; revocation passes but is not the highest; raw full1024 EER is unchanged; the next stage can optimize raw binary.

## 10. Next Work

Recommended next stage: `RawBinary-TailImprove` or `SoftBinary-TailImprove` after paper results.
