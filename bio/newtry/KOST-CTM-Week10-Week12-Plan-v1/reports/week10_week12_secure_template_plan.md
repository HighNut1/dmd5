# Week10-Week12 Secure Fingerprint Template Plan

## 0. Executive Decision

当前路线已经进入明确的 **representation bottleneck** 阶段。Week9C 说明 ECC/decoder 不是主瓶颈；Week9F 说明 linear head-only 没有稳健超过 replay；Week9G 说明旧 Week7A embedding screen 不够；Week9I 说明扩大数据后从头训练 small CNN 也不够。

因此后续不再继续盲目堆 decoder、ECC、linear head 或 small-CNN family。下一阶段采用两步策略：

1. **Week10: 低成本审计与资产门控**
   - 不训练主模型。
   - 不访问 DB2。
   - 只用 Week9F/Week9I 已导出的 bit、score、embedding 与 Week9H split。
   - 判断 reliability mask、calibration、hard-negative/domain drift、fingerprint teacher 是否有正信号。
   - Week10D teacher asset gate must start in parallel with Week10A-C, because Week11 depends on whether a fingerprint-native teacher/prior is actually usable.

2. **Week11-Week12: 条件触发的 MTSC-lite 主线**
   - 只有 Week10 看到可迁移正信号或 teacher gate 通过时才进入。
   - 目标是 fingerprint-native, teacher-guided, identity-disjoint stable code。
   - 若 Week11 仍不能显著超过 Week9F，则停止当前 secure-template 技术线，转 failure-aware paper pack。

## 1. Current Baselines

| Source | Method | Selection split | GAR | FAR | Notes |
| --- | --- | --- | ---: | ---: | --- |
| Week9B | A2_SIMHASH_RP768 + stable_topk + erasure_weighted | dev/inner | 0.204427 | 0.022874 | strong secure-template baseline |
| Week9F | C0_SIMHASH_REPLAY + erasure_weighted | identity-disjoint CV holdout | 0.203288 | 0.022436 | current most trustworthy baseline |
| Week9I | I2_STABLEDG_SMALLCNN + WALSH + erasure_weighted | expanded identity-disjoint CV holdout | 0.095884 | 0.022066 | small-CNN family failed |

Week9H safe pool:

| Pool | Identities | Rows | Role |
| --- | ---: | ---: | --- |
| current safe nonfinal | 25 | 1200 | train/CV only |
| DB1 inner safe nonfinal | 60 | 480 | train/CV only |
| total safe expanded pool | 85 | 1680 | train/CV only |
| DB1 final diagnostic | 40 | 320 | diagnostic only |

Primary baseline to beat:

```text
Week9F CV holdout GAR/FAR = 0.20328776041666666 / 0.022435897435897436
```

## 2. Non-Negotiable Protocol

- DB2 remains sealed.
- DB1 final is diagnostic-only.
- DB1 final cannot be used for training, bit selection, threshold fitting, calibration fitting, early stopping, model choice, mask selection, teacher fitting, or candidate selection.
- Candidate selection uses only safe nonfinal identity-disjoint CV holdout.
- No deploy-ready or fresh-validation claim.
- No external download during experiments unless a phase explicitly performs an asset gate and records source/license.
- Old Week8/Week9 directories are read-only.
- Every phase writes into a new directory.
- Every phase records resource audit, split manifest, decision JSON, report, and py_compile result if scripts are created.

## 3. Main Technical Hypothesis

The secure-template layer is not the first bottleneck. The first bottleneck is:

```text
holdout same-finger bit flip remains too high
```

Observed evidence:

| Evidence | Value | Interpretation |
| --- | ---: | --- |
| Week9B stable_topk SIMHASH genuine flip | ~0.35 | stable bits still unstable |
| Week9F trained head train/holdout gap | ~0.008 / ~0.353 | identity shortcut |
| Week9I I2 WALSH train/holdout flip | 0.207543 / 0.417693 | small CNN fails on unseen identities |
| Week9I best GAR/FAR | 0.095884 / 0.022066 | FAR ok, recovery poor |

The next successful method must reduce holdout genuine flip while preserving impostor randomness and FAR.

## 4. Week10 Plan: Low-Cost Audits

Week10 has four subphases. Week10A-C use existing outputs only. Week10D gates external/fingerprint-native teacher assets without committing to a full training run.

Execution order:

```text
Week10A/B/C low-cost audits
AND Week10D teacher asset gate
run in parallel.

Week11 cannot start until Week10D writes an asset decision.
```

### Week10A: Reliability Mask Audit

Goal:

Determine whether global, balanced, diverse, or enrollment-side reliability masks can extract more stable bits from Week9F/Week9I outputs without training a model.

Inputs:

- Week9F `fold_eval_summary.csv`, `fold_bit_stability_audit.csv`, checkpoints/bit logic.
- Week9I embeddings and fold eval outputs.
- Week9H expanded split manifest.

Policies:

| Policy | Meaning |
| --- | --- |
| stable_topk | low genuine flip |
| balanced_stable_topk | low genuine flip plus bit balance |
| diverse_stable_topk | low genuine flip plus low correlation |
| domain_stable_topk | low source drift |
| enrollment_reliability_mask | use enrollment impressions to mark stable bits |

K values:

```text
128, 192, 256, 384, 512, 768
```

Metrics:

| Metric | Gate |
| --- | --- |
| CV holdout GAR at FAR <= 0.023 | must improve over Week9F to be meaningful |
| holdout genuine flip | target >= 10% relative reduction |
| impostor flip | should remain near 0.5 |
| wrong-key GAR | must remain 0.0 |
| DB1 final diagnostic | report only |

Deliverables:

- `results/resource_audit.json`
- `results/bit_reliability_audit.csv`
- `results/mask_tradeoff.csv`
- `results/week10a_decision.json`
- `reports/week10a_reliability_mask_audit_report.md`

Continue condition:

```text
Main positive signal:
CV holdout GAR > 0.23 at FAR <= 0.023

Auxiliary signal only:
holdout genuine flip improves by >= 10% without increasing FAR,
but CV holdout GAR does not exceed 0.23.
```

If only the auxiliary signal is present, reliability masks may be used as a Week11/Week12 component but cannot by themselves trigger Week11. If neither signal is present, reliability mask is auxiliary only.

Trigger rule:

```text
Week10A main positive signal can independently support Week11.
Week10A auxiliary signal cannot independently support Week11.
Week10A auxiliary signal can support Week11 only when combined with:
  - Week10C actionable hard-negative/domain-drift evidence, or
  - Week10D teacher asset gate pass.
```

### Week10B: Protected Score Calibration Scan

Goal:

Check whether operating-point/calibration issues still hide recoverable signal, especially after Week8C showed EER and balanced can disagree.

Inputs:

- Week9F and Week9I fold-level protected scores if available.
- If only accept/block-ratio summaries are available, derive calibration from block-ratio/protected-score outputs generated in Week10A.

Methods:

| Method | Purpose |
| --- | --- |
| tanh scaling | robust bounded score normalization |
| z-score by source | reduce current/db1 score scale drift |
| logistic calibration | monotonic supervised calibration on nonfinal holdout only |
| cohort normalization | compare against source/fold cohort distribution |

Metrics:

| Metric | Gate |
| --- | --- |
| GAR at FAR <= 0.023 | target > 0.23 |
| threshold stability across folds | lower is better |
| DB1 final replay | diagnostic only |
| calibration overfit warning | true if holdout improves but diagnostic FAR explodes |

Deliverables:

- `results/resource_audit.json`
- `results/calibration_scan.csv`
- `results/threshold_replay.csv`
- `results/week10b_decision.json`
- `reports/week10b_protected_calibration_report.md`

Continue condition:

```text
Any calibration method reaches GAR > 0.23 at FAR <= 0.023
AND does not trigger diagnostic overfit warning
```

If not met, calibration is not a main lever.

### Week10C: Hard-Negative And Domain-Drift Audit

Goal:

Identify whether false accepts and unstable genuine pairs cluster by source, fold, identity, image quality, or nearest-neighbor collapse.

Inputs:

- Week9H expanded split.
- Week9F replay embeddings/bits if available.
- Week9I embeddings.
- Week10A/10B generated protected scores if available.

Analyses:

| Analysis | Question |
| --- | --- |
| source classifier AUC | are current/db1 embeddings separable by source? |
| top impostor false accepts | are errors cross-source or within-source? |
| per-identity error heatmap | are a few identities causing most errors? |
| genuine flip distribution | are failures caused by global instability or tail identities? |
| fold variance | are results split-sensitive? |

Metrics:

| Metric | Interpretation |
| --- | --- |
| source AUC > 0.80 | strong domain shortcut risk |
| top 1% impostor concentration | hard-negative cluster risk |
| fold GAR std high | split instability |
| current-db1 false accept enrichment | domain alignment required |

Deliverables:

- `results/resource_audit.json`
- `results/source_classifier_audit.json`
- `results/hard_negative_pairs.csv`
- `results/per_identity_error_map.csv`
- `results/domain_drift_summary.csv`
- `results/week10c_decision.json`
- `reports/week10c_hard_negative_domain_drift_report.md`

Continue condition:

```text
If errors are source/domain clustered, Week11 must include source-balanced sampling and domain consistency.
If errors are identity-tail clustered, Week11 must include hard-negative mining or quality filtering.
If no actionable structure is found, current technical line weakens.
```

### Week10D: Fingerprint Teacher Asset Gate

Goal:

Decide whether SourceAFIS/FingerNet/DeepPrint-like teacher signals are usable before committing to MTSC-lite.

Scope:

- This phase may inspect local availability and licenses.
- It should not train the main model.
- It should not use DB2.
- It should not treat external teacher output as a candidate by itself.

Assets to check:

| Asset | Priority | Gate |
| --- | --- | --- |
| SourceAFIS | highest | license clear, runnable locally, scores correlate with labels/errors |
| FingerNet-style maps | medium | code/license clear or self-implemented proxy feasible |
| DeepPrint-like teacher | medium | license/weights/data compatible |
| IFViT/Minutiae-guided ViT | low for now | high complexity; only later |

Teacher feasibility metrics:

| Metric | Gate |
| --- | --- |
| teacher genuine/impostor separation on safe holdout | positive |
| teacher score correlation with false accepts | useful for hard-negative mining |
| teacher score correlation with bit flip | useful for stability weighting |
| license clarity | required before integration |

Deliverables:

- `results/resource_audit.json`
- `results/asset_license_gate.csv`
- `results/teacher_score_feasibility.csv`
- `results/week10d_decision.json`
- `reports/week10d_teacher_asset_gate_report.md`

Continue condition:

```text
At least one fingerprint-native teacher/prior is runnable and gives useful correlation,
OR Week10A/B/C show enough non-teacher signal to justify BioDeepHash-style direct stable code.
```

## 5. Week10 Decision Gate

At the end of Week10, create:

- `newtry/KOST-CTM-Week10-DecisionGate-v1/results/week10_decision.json`
- `newtry/KOST-CTM-Week10-DecisionGate-v1/reports/week10_decision_gate_report.md`

Decision fields:

```json
{
  "continue_to_week11_mtsc_lite": false,
  "continue_to_biodeephash_style_backup": false,
  "stop_current_secure_template_line": false,
  "teacher_asset_gate_passed": false,
  "reliability_mask_main_positive_signal": false,
  "reliability_mask_auxiliary_signal": false,
  "calibration_positive_signal": false,
  "domain_drift_actionable": false,
  "candidate_ready_for_db2": false,
  "candidate_ready_for_freeze": false
}
```

Week11 is allowed only if:

```text
teacher_asset_gate_passed == true
OR calibration_positive_signal == true
OR domain_drift_actionable == true
OR reliability_mask_main_positive_signal == true
```

`reliability_mask_auxiliary_signal == true` is useful supporting evidence, but it is not sufficient by itself to start Week11. It can only strengthen a Week11 go decision when paired with `domain_drift_actionable == true` or `teacher_asset_gate_passed == true`. If all main signals are false, stop the current technical line.

## 6. Week11 Main Route: MTSC-Lite

Full name:

```text
Minutiae-Teacher Stable Code Lite
```

Goal:

Train a fingerprint-native stable-code model that improves identity-disjoint secure-template recovery.

Architecture concept:

```text
fingerprint image
  -> ResNet34/KOST-compatible backbone or A2-preserving adapter
  -> local ridge / ROI / teacher-guided branch
  -> 1024D prebinary representation
  -> straight-through binary/stable-code head
  -> reliability-masked secure template
```

Candidate registry:

| Candidate | Description | Required |
| --- | --- | --- |
| M0_REPLAY | Week9F C0 replay reproduced under Week11 code | yes |
| M1_A2_ADAPTER_STABLE | A2/KOST preserve + adapter + stable-code loss | yes |
| M2_SOURCE_BALANCED_STABLE | M1 plus source-balanced/domain consistency | yes |
| M3_TEACHER_GUIDED_STABLE | M2 plus SourceAFIS/FingerNet-style teacher signal | if Week10D passes |
| M4_BIODEEPHASH_STYLE | direct stable code without teacher | backup |

Replay hard gate:

```text
M0_REPLAY must reproduce Week9F C0_SIMHASH_REPLAY within tolerance before M1-M4 training.
If M0 replay fails, stop Week11 before training and debug the evaluator/protocol.
```

Tolerance:

| Metric | Required |
| --- | --- |
| M0 CV holdout GAR | within +/- 0.005 of Week9F 0.20328776041666666 |
| M0 CV holdout FAR | within +/- 0.002 of Week9F 0.022435897435897436 |
| M0 wrong-key GAR | 0.0 |
| DB1 final role | diagnostic-only |

Training data:

- Week9H safe expanded pool: 85 identities / 1680 rows.
- 5-fold source-stratified identity-disjoint CV.
- DB1 final diagnostic only after selection.

Losses:

| Loss | Purpose |
| --- | --- |
| identity / pair loss | preserve recognition signal |
| genuine bit flip loss | same-finger code stability |
| impostor decorrelation loss | keep FAR controlled |
| bit balance / entropy loss | avoid collapsed bits |
| quantization margin loss | prebinary far from zero |
| A2 preserve/distillation loss | avoid Week9I-style collapse |
| source/domain consistency loss | reduce current/db1 drift |
| teacher score loss | align with fingerprint-native matcher/prior |

Primary selection metric:

```text
CV holdout GAR at FAR <= 0.023, wrong-key GAR == 0.0
```

Week11 success gate:

```text
CV holdout GAR >= 0.30 at FAR <= 0.023
OR
CV holdout GAR improves by >= 0.05 absolute over Week9F
AND CV holdout FAR <= 0.023
AND holdout genuine flip decreases by >= 20% relative
```

Both branches are FAR-guarded. Any high-GAR result with CV holdout FAR > 0.023 is a diagnostic observation, not a Week11 success.

Additional guards:

| Guard | Requirement |
| --- | --- |
| wrong-key GAR | 0.0 |
| DB1 final diagnostic FAR | <= 0.04 preferred; warning if > 0.05 |
| train/holdout flip gap | must not repeat Week9D/Week9F overfit pattern |
| source drift | must decrease vs Week9I |
| fold variance | report and penalize unstable folds |

Week11 deliverables:

- `results/resource_audit.json`
- `results/training_summary.csv`
- `results/cv_split_manifest.json`
- `results/embedding_export_summary.csv`
- `results/bit_stability_by_fold.csv`
- `results/fold_eval_summary.csv`
- `results/cv_eval_summary.csv`
- `results/teacher_ablation.csv`
- `results/week11_decision.json`
- `reports/week11_mtsc_lite_report.md`
- checkpoints and embeddings per fold.

Week11 stop condition:

```text
If M0 replay fails, stop before M1-M4 training.
If M0 replay passes but no candidate exceeds Week9F by >= 0.05 GAR absolute at FAR <= 0.023,
and no candidate reduces holdout genuine flip by >= 20%,
stop current secure-template technical line.
```

## 7. Week12 Final Template And Leakage Lite Audit

Week12 only runs if Week11 passes.

Goal:

Take the best Week11 representation and test whether it can support a more complete final secure-template story before any DB2 use.

Subphases:

### Week12A: Reliability-Masked Final Template

Evaluate final template construction:

```text
stable binary code
  -> reliability mask / helper metadata
  -> secure sketch / fuzzy commitment prototype
  -> SHA-256 final template
```

Metrics:

| Metric | Target |
| --- | --- |
| 32-bit GAR/FAR | >= Week11 selected result |
| 48-bit GAR/FAR | GAR >= 0.20 at FAR <= 0.023 |
| wrong-key/no-key GAR | 0.0 |
| DB1 final diagnostic FAR | <= 0.04 preferred |

### Week12B: Helper Leakage Lite

Proxy audits:

| Audit | Purpose |
| --- | --- |
| helper-only linkability AUC | can helper metadata link same user? |
| cross-key helper correlation | tests renewability/unlinkability |
| multi-record attack proxy | tests repeated enrollment leakage |
| entropy accounting | conservative bit security estimate |

Week12 pass gate:

```text
48-bit GAR >= 0.20 at FAR <= 0.023
AND wrong-key/no-key GAR == 0.0
AND helper-only linkability AUC <= 0.55 preferred, <= 0.60 maximum
AND cross-key helper correlation is close to random baseline
AND multi-record attack proxy does not exceed pre-registered candidate-space reduction bound
AND no multi-record leakage warning
```

Only after Week12 pass may a separate DB2 gate be planned. Week12 itself does not access DB2.

## 8. Milestones And Timeline

| Phase | Training | GPU | Duration | Decision |
| --- | --- | --- | --- | --- |
| Week10A Reliability Mask | no | no | 1-2 days | mask positive or auxiliary |
| Week10B Calibration | no | no | 1 day | calibration positive or auxiliary |
| Week10C Hard-Negative/Drift | no | no | 1-2 days | identifies Week11 requirements |
| Week10D Teacher Asset Gate | no main training | optional CPU/GPU light | 1-2 days, parallel with A-C | teacher usable or not |
| Week10 Decision Gate | no | no | half day | go/no-go Week11 |
| Week11 M0 replay gate | no new model | no | half day | must reproduce Week9F before training |
| Week11 MTSC-lite M1-M4 | yes | yes | 4-7 days after M0 pass | pass/fail technical line |
| Week12 Final Template + Leakage | no new main model | CPU/GPU mixed | 2-4 days | privacy-audit readiness |

## 9. Risk Register

| Risk | Symptom | Mitigation |
| --- | --- | --- |
| Teacher asset not usable | license unclear or poor correlation | fallback to BioDeepHash-style direct stable code |
| Data too small | Week11 overfits like Week9D | strict identity-disjoint CV; early stop line |
| Source imbalance | current/db1 shortcut | source-balanced sampler and domain consistency |
| Helper leakage | linkability AUC high | do not claim security; redesign helper/final template |
| Calibration overfit | holdout improves but diagnostic FAR spikes | diagnostic warning, not candidate |
| Metric gaming | improves GAR by raising FAR | fixed FAR guardrail and wrong-key gate |

## 10. Recommended Immediate Next Command

Start with Week10A:

```bash
python newtry/KOST-CTM-Week10A-ReliabilityMaskAudit-v1/run_week10a_reliability_mask_audit.py \
  --week9f-dir newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1 \
  --week9i-dir newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1 \
  --week9h-dir newtry/KOST-CTM-Week9H-DataExpansionAudit-v1 \
  --run \
  --no-network \
  --no-db2
```

Expected Week10A conclusion:

- If no improvement, reliability masks are auxiliary.
- If GAR exceeds 0.23 at FAR <= 0.023, mark main positive signal.
- If only flip improves, mark auxiliary signal and do not let it trigger Week11 alone.

Start Week10D in parallel:

```bash
python newtry/KOST-CTM-Week10D-TeacherAssetGate-v1/run_week10d_teacher_asset_gate.py \
  --week9h-dir newtry/KOST-CTM-Week9H-DataExpansionAudit-v1 \
  --run \
  --no-db2
```

Week11 must wait for Week10D's asset decision, even if Week10A-C finish earlier.

## 11. Final Position

The project should continue only under a stricter experimental contract:

1. Beat Week9F, not Week9D.
2. Reduce holdout genuine bit flip, not only training flip.
3. Keep FAR, wrong-key, no-key, and helper leakage under control.
4. Use fingerprint-native priors only after license and correlation gates.
5. Stop the current technical line if Week11 fails the pre-registered gate.
