# RAB Branch Audit

- Code available: `True`
- Best prior EER: `0.06592775041050902` via `RAB-v0`
- CV mean/std: `0.05904761904761905` / `0.031780140406597296`
- Stability issue: `True`
- New FA > corrected FA: `True`

| version | fusion | eer | new_FA | corrected_FA |
| --- | --- | --- | --- | --- |
| Final-D4-reference | hard-binary weighted CTM | 0.07289326765188835 |  |  |
| RAB-v0 | global+best_multi_region | 0.06592775041050902 |  |  |
| RAB-v1 | global+block_stable-bit | 0.07963875205254517 | 41 | 21 |
| RAB-v2 | global+block_average | 0.07963875205254517 | 41 | 21 |
| RAB-v3 | block_subkey_protection | 0.2266830870279146 |  |  |

Recommendation: Do not revive RAB-KOST as primary Week5B path unless paired with new robust backbone/local descriptor.
