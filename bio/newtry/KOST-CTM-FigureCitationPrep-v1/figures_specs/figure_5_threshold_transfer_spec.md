# Figure 5. Threshold transfer

## Purpose
Summarize the threshold-transfer failure and the frozen zNorm/T11 diagnostic repair.

## Panel Layout
Three blocks or bars: raw dev EER failure, raw T4 near miss, zNorm T11 frozen confirm.

## Data Source
FinalCandidate threshold table; ManuscriptPolish threshold-transfer section.

## Exact Metrics To Display
- raw dev EER threshold: FAR = 0.000328, FRR = 0.961905
- raw T4: FAR = 0.096880, FRR = 0.052381, balanced = 0.074631
- zNorm T11: FAR = 0.0725779967, FRR = 0.0714285714, balanced = 0.0720032841
- threshold = -2.097459635896624

## Caption Draft
Threshold-transfer history. The final zNorm/T11 result is a frozen current-protocol diagnostic threshold-transfer pass.

## Claim Caveat
Fresh held-out validation remains required before broader threshold-transfer claims.

## Suggested Visual Elements
Grouped FAR/FRR bars, with the T11 bar visually balanced and labeled frozen confirm.

## Manual Drawing Or Table-generated
Can be generated from the threshold table; manual label polishing recommended.
