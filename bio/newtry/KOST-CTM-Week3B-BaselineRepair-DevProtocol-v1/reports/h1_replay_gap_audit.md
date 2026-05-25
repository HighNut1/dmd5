# H1 Replay Gap Audit

- expected / actual EER: 0.07242364532019703 / 0.07569786535303777
- expected / actual allpairs: 0.09170258620689656 / 0.09181034482758621
- full1024 diff: 0.0
- embedding MAE: 0.0
- likely issue: selected_dims_or_final_d4_adapter_mismatch, pair_table_or_eer_adapter_mismatch
- repair feasible now: false

The H1 checkpoint/export/preprocess path is not the primary suspect because embedding MAE and full1024 replay are exact. The gap should be treated as a Final-D4 selected-dim/evaluator adapter reconstruction issue until the exact historical evaluator path is recovered.
