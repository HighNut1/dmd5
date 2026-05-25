# H1 Baseline Repair Plan

- expected / actual EER: 0.07242364532019703 / 0.07569786535303777
- expected / actual allpairs: 0.09170258620689656 / 0.09181034482758621

## Steps

- Reproduce H1 exporter on old protocol reference images.
- Diagnose preprocessing, checkpoint, tensor stage, selected dims, and distance metric ordering.
- Restore trusted H1 old-protocol replay before reporting H1 fresh baseline.
- Do not use H1 repair to tune KOST, zNorm, T11, or any protected candidate.
- Once H1 replay passes, compute H1 fresh baseline on the same frozen FVC2002_DB1 split only as a baseline report, not tuning.
- If H1 cannot be repaired, use an alternative trusted baseline and mark the caveat.
