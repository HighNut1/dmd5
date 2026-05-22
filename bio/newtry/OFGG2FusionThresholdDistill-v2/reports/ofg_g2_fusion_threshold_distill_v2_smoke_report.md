# OFGG2FusionThresholdDistill-v2 Smoke Report

## 1. Files Created
- `cache/teacher_scores_calibration.csv`
- `cache/teacher_scores_final_allpairs.csv`
- `cache/teacher_scores_final_test.csv`
- `cache/teacher_scores_validation.csv`
- `configs/threshold_distill_v2_headonly.json`
- `configs/threshold_distill_v2_layer4_head.json`
- `configs/threshold_distill_v2_smoke.json`
- `results/evaluator_scaffold_report.json`
- `results/frozen_threshold_recheck.csv`
- `results/input_resource_audit.json`
- `results/loss_smoke_report.json`
- `results/smoke_summary.csv`
- `results/smoke_summary.json`
- `results/teacher_score_builder_report.json`
- `results/teacher_split_distribution.csv`
- `results/teacher_threshold_reconstruction.json`
- `results/trainer_scaffold_smoke.json`
- `run_ofg_g2_fusion_threshold_distill_v2.py`
- `src/__init__.py`
- `src/__pycache__/__init__.cpython-312.pyc`
- `src/__pycache__/common_eval_runner.cpython-312.pyc`
- `src/__pycache__/distill_dataset.cpython-312.pyc`
- `src/__pycache__/distill_trainer.cpython-312.pyc`
- `src/__pycache__/embedding_exporter.cpython-312.pyc`
- `src/__pycache__/h1_model_loader.cpython-312.pyc`
- `src/__pycache__/pair_table_loader.cpython-312.pyc`
- `src/__pycache__/reporting.cpython-312.pyc`
- `src/__pycache__/resource_audit.cpython-312.pyc`
- `src/__pycache__/smoke_checks.cpython-312.pyc`
- `src/__pycache__/teacher_score_builder.cpython-312.pyc`
- `src/__pycache__/threshold_aware_losses.cpython-312.pyc`
- `src/__pycache__/threshold_boundary.cpython-312.pyc`
- `src/common_eval_runner.py`
- `src/distill_dataset.py`
- `src/distill_trainer.py`
- `src/embedding_exporter.py`
- `src/h1_model_loader.py`
- `src/pair_table_loader.py`
- `src/reporting.py`
- `src/resource_audit.py`
- `src/smoke_checks.py`
- `src/teacher_score_builder.py`
- `src/threshold_aware_losses.py`
- `src/threshold_boundary.py`

## 2. Resource Audit
- H1 checkpoint: `True` /root/autodl-tmp/cui/bio/newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth
- H1 embeddings: train=`True`, test=`True`
- G2 teacher resources: script=`True`, grid=`True`, selected=`True`, final_eval=`True`
- pair tables: calibration=`True`, validation=`True`, final_test=`True`
- threshold transfer resources: report=`True`, frozen_eval=`True`, candidates=`True`, script=`True`
- common evaluator: `True` /root/autodl-tmp/cui/bio/newtry/common/evaluate_embeddings.py

## 3. Teacher Reconstruction
- formula: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- final EER expected / actual / diff: `0.06683087027914614` / `0.06683087027914614` / `0.0`
- allpairs expected / actual / diff: `0.09102011494252873` / `0.09102011494252873` / `0.0`
- calibration threshold: `-3.942713499069214`
- final optimal threshold: `-1.4001063108444214`
- frozen final FAR / FRR: `0.00016420361247947455` / `0.9619047619047619`
- threshold failure reproduced: `True`

## 4. Loss Smoke
- teacher_score_regression_loss: `5.318222974892706e-05`
- boundary_margin_loss: `0.0`
- hard_pair_loss: `0.0`
- finite: `True`
- development-only: `True`
- final-test-used-for-loss: `False`

## 5. Trainer Scaffold
- H1 loaded: `True`
- trainable params head-only: `627812`
- trainable params layer4+head: `13735012`
- one batch forward: `True`
- one batch loss: `True` loss=`4.5837907791137695`
- checkpoint saved: `False`

## 6. Evaluator Scaffold
- common evaluator readable: `True`
- future output dirs: embeddings=`/root/autodl-tmp/cui/bio/newtry/OFGG2FusionThresholdDistill-v2/embeddings/future_candidate`, eval=`/root/autodl-tmp/cui/bio/newtry/OFGG2FusionThresholdDistill-v2/results/future_candidate_100seed`
- no full eval run: `True`

## 7. Decision
- ready_for_training: `True`
- blocking issues: `[]`
- recommended next training matrix:
  - head-only: steps 2/4/8, lr 1e-7 or 5e-8, lambda_reg=1.0, lambda_boundary=0.1, lambda_hard=0.2, preserve_weight=strong
  - layer4+head: steps 2/4/8/12, lr 5e-8 or 1e-8, lambda_reg=1.0, lambda_boundary=0.05/0.1, lambda_hard=0.1/0.2, preserve_weight=strong
- future evals: `100-seed Final-D4 EER, full1024 EER, allpairs EER, overlap proxy, unknown-key EER, revocation, bit_flip_vs_H1, selected_bit_flip_vs_H1, new_FA_count / corrected_FA_count`
- success criteria: `100-seed Final-D4 EER < 0.070; unknown-key <= 0.001; revocation >= 0.396; full1024/allpairs/overlap no worse than H1/Final-D4 guardrails; final test not used for selection`

## 8. Safety
- old directories modified: `False`
- training started: `False`
- final test used for selection/training: `False`
- files written:
  - `cache/teacher_scores_calibration.csv`
  - `cache/teacher_scores_final_allpairs.csv`
  - `cache/teacher_scores_final_test.csv`
  - `cache/teacher_scores_validation.csv`
  - `configs/threshold_distill_v2_headonly.json`
  - `configs/threshold_distill_v2_layer4_head.json`
  - `configs/threshold_distill_v2_smoke.json`
  - `results/evaluator_scaffold_report.json`
  - `results/frozen_threshold_recheck.csv`
  - `results/input_resource_audit.json`
  - `results/loss_smoke_report.json`
  - `results/smoke_summary.csv`
  - `results/smoke_summary.json`
  - `results/teacher_score_builder_report.json`
  - `results/teacher_split_distribution.csv`
  - `results/teacher_threshold_reconstruction.json`
  - `results/trainer_scaffold_smoke.json`
  - `run_ofg_g2_fusion_threshold_distill_v2.py`
  - `src/__init__.py`
  - `src/__pycache__/__init__.cpython-312.pyc`
  - `src/__pycache__/common_eval_runner.cpython-312.pyc`
  - `src/__pycache__/distill_dataset.cpython-312.pyc`
  - `src/__pycache__/distill_trainer.cpython-312.pyc`
  - `src/__pycache__/embedding_exporter.cpython-312.pyc`
  - `src/__pycache__/h1_model_loader.cpython-312.pyc`
  - `src/__pycache__/pair_table_loader.cpython-312.pyc`
  - `src/__pycache__/reporting.cpython-312.pyc`
  - `src/__pycache__/resource_audit.cpython-312.pyc`
  - `src/__pycache__/smoke_checks.cpython-312.pyc`
  - `src/__pycache__/teacher_score_builder.cpython-312.pyc`
  - `src/__pycache__/threshold_aware_losses.cpython-312.pyc`
  - `src/__pycache__/threshold_boundary.cpython-312.pyc`
  - `src/common_eval_runner.py`
  - `src/distill_dataset.py`
  - `src/distill_trainer.py`
  - `src/embedding_exporter.py`
  - `src/h1_model_loader.py`
  - `src/pair_table_loader.py`
  - `src/reporting.py`
  - `src/resource_audit.py`
  - `src/smoke_checks.py`
  - `src/teacher_score_builder.py`
  - `src/threshold_aware_losses.py`
  - `src/threshold_boundary.py`
