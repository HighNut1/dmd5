# Figure 3. Score geometry preservation

## Purpose
Explain why QCTF and KSP lost signal while KOST preserved correct-key score geometry.

## Panel Layout
Three panels: QCTF quantization, KSP CountSketch, KOST orthogonal transform.

## Data Source
FinalCandidate failure history; QCTF/SystemB and KSP summaries; KOST final metrics.

## Exact Metrics To Display
- G2 oracle EER = 0.0668308703
- QCTF protected EER = 0.0760262726
- KSP protected EER = 0.0717569787
- KOST final reference EER = 0.0642036125
- allpairs = 0.0901580460

## Caption Draft
Conceptual score-geometry comparison. KOST uses an orthogonal map to preserve the inner-product geometry used by the correct-key soft and ternary matcher.

## Claim Caveat
Do not present the schematic as a formal security proof.

## Suggested Visual Elements
Use paired scatter/rank schematics or distance-distribution cartoons; label QCTF/KSP as signal-losing and KOST as score-preserving.

## Manual Drawing Or Table-generated
Manual schematic recommended unless existing score tables are converted into a simple bar chart.
