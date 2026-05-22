# Figure 4. Key-gating security transition

## Purpose
Show the transition from KOST v1 unknown/leakage failures to key-gated storage diagnostics.

## Panel Layout
Two panels: before key-gating and after key-gating; include strict key/tag rejection and no-key leakage metric.

## Data Source
FinalCandidate security table; ClaimAudit security and limitation audits.

## Exact Metrics To Display
- unknown pass = true under strict key/tag rejection
- stolen sub7 = true
- revocation pass = true
- leakage improved = true
- no-key NN top1 = 0.033333

## Caption Draft
Key-gated storage repairs the current-protocol unknown-key and no-key leakage diagnostics while preserving correct-key matching.

## Claim Caveat
Strict key/tag rejection is required; no-key leakage is improved but not zero; with-key invertibility risk remains.

## Suggested Visual Elements
Before/after blocks with a rejected wrong-key path, a correct-key unwrap path, and a leakage diagnostic badge.

## Manual Drawing Or Table-generated
Manual drawing recommended; security metrics can be read from the final security table.
