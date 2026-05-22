# Reproduction Package

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

## Scripts

- `reproduce_final_candidate.sh` reruns the FinalCandidate packaging flow and copies the main metrics/decision into `reproduction_run/`.
- `replay_final_metrics.sh` performs a narrow read-only replay from Phase2D frozen artifacts into `reproduction_run/replayed_metrics.json`.

Neither script changes old experiment directories, retrains a model, searches thresholds, or adds candidates.
