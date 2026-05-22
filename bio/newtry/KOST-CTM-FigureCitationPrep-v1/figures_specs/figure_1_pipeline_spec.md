# Figure 1. KOST-KG pipeline

## Purpose
Show how the protected matcher transforms a fingerprint representation into a key-gated score-preserving template and frozen zNorm/T11 matcher.

## Panel Layout
Single left-to-right pipeline with six blocks: image, prebinary z, G2 u/t/a, Hadamard q8 KOST, key-gated storage, correct-key unwrap and zNorm/T11.

## Data Source
ManuscriptPolish method section; FinalCandidate method equations.

## Exact Metrics To Display
- method = KOST-KG-H2-zNorm-T11
- threshold = -2.097459635896624
- reference EER = 0.0642036125

## Caption Draft
Pipeline of the KOST-KG-H2-zNorm-T11 current-protocol candidate. The figure should show score-sufficient statistics, orthogonal score preservation, key-gated storage, and frozen zNorm/T11 matching.

## Claim Caveat
Current-protocol frozen diagnostic success only; fresh held-out validation remains required.

## Suggested Visual Elements
Use icons or labeled boxes for image, vector z, u/t/a equations, Hadamard block, key/salt lock, unwrap, and threshold decision.

## Manual Drawing Or Table-generated
Manual drawing recommended; formulas and metrics can be copied from tables.
