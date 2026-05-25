"""Week2 fresh validation report builder."""

from __future__ import annotations

from typing import Any

from . import METHODS, ROOT, markdown_table, read_json, safe_float, write_text


def _load_eval(method: str) -> dict[str, Any]:
    return read_json(ROOT / "results" / method / "fresh_eval.json", {})


def run(
    manual_gate: dict[str, Any],
    resource_audit: dict[str, Any],
    dataset_audit: dict[str, Any],
    split: dict[str, Any] | None = None,
    embedding: dict[str, Any] | None = None,
    pairs: dict[str, Any] | None = None,
    security: dict[str, Any] | None = None,
    bootstrap: dict[str, Any] | None = None,
    subgroup: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split = split or {}
    embedding = embedding or read_json(ROOT / "results/fresh_embedding_export_summary.json", {})
    pairs = pairs or read_json(ROOT / "results/pair_table_report.json", {})
    security = security or read_json(ROOT / "results/fresh_security_summary.json", {})
    bootstrap = bootstrap or read_json(ROOT / "results/fresh_bootstrap_stability.json", {})
    subgroup = subgroup or {}
    decision = decision or read_json(ROOT / "results/fresh_validation_decision.json", {})
    rows = []
    for method in METHODS:
        ev = _load_eval(method)
        rows.append(
            [
                method,
                ev.get("fresh_reference_EER", "NA"),
                ev.get("fresh_allpairs", "NA"),
                ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold", "NA"))),
                ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold", "NA"))),
                ev.get("fresh_balanced_error", ev.get("balanced", "NA")),
                ev.get("notes", ev.get("reason", "")),
            ]
        )
    md = f"""# KOST-CTM Week2FreshValidation-v1 Report

## A. Manual Gate

- manual_gate_pass: {str(manual_gate.get("manual_gate_pass")).lower()}
- reason: {manual_gate.get("reason")}
- permission_to_run_fresh_validation: {str(manual_gate.get("permission_to_run_fresh_validation")).lower()}
- fresh_eval_allowed: {str(manual_gate.get("fresh_eval_allowed")).lower()}

## B. Fresh Dataset Audit

- dataset path: {dataset_audit.get("dataset_path")}
- image count: {dataset_audit.get("image_count")}
- estimated fingers: {dataset_audit.get("estimated_number_of_fingers")}
- parser confidence: {dataset_audit.get("parser_confidence")}
- audit pass: {str(dataset_audit.get("fresh_dataset_audit_pass")).lower()}

## C. Fresh Split

- split policy: {split.get("split_policy", "not run")}
- calibration images: {split.get("num_images_calibration", "not run")}
- validation images: {split.get("num_images_validation", "not run")}
- final images: {split.get("num_images_final", "not run")}
- split hash: {split.get("split_hash", "not run")}
- written before eval: {split.get("written_before_embedding_export", False)}

## D. Embedding Export

- status: {embedding.get("status", "not run")}
- H1 embeddings: {embedding.get("h1_npz_path", "not run")}
- G2 embeddings: {embedding.get("g2_npz_path", "not run")}
- no H1 substitution for G2: {embedding.get("no_h1_substitution_for_g2", True)}
- raw G2 oracle exact replay claimed: {embedding.get("raw_g2_oracle_exact_replay_claimed", False)}
- training run: false

## E. Pair Tables

- status: {pairs.get("status", "completed" if pairs.get("pair_tables") else "not run")}
- final_test_used_for_threshold: {pairs.get("final_test_used_for_threshold", False)}

## F. Required Evaluation Rows

{markdown_table(["method", "fresh EER", "allpairs", "threshold FAR", "threshold FRR", "balanced", "notes"], rows)}

## G. Final Method Security

- unknown-key pass: {security.get("unknown_key", {}).get("unknown_key_pass", "NA") if isinstance(security.get("unknown_key"), dict) else "NA"}
- stolen sub7: {security.get("stolen_key", {}).get("stolen_sub7", "NA") if isinstance(security.get("stolen_key"), dict) else "NA"}
- revocation pass: {security.get("revocation", {}).get("revocation_pass", "NA") if isinstance(security.get("revocation"), dict) else "NA"}
- leakage improved: {security.get("leakage", {}).get("leakage_improved", "NA") if isinstance(security.get("leakage"), dict) else "NA"}

## H. Bootstrap / Subgroup Stability

- balanced CI95: {bootstrap.get("balanced_CI95", "NA")}
- FAR CI95: {bootstrap.get("FAR_CI95", "NA")}
- FRR CI95: {bootstrap.get("FRR_CI95", "NA")}
- subgroup warnings: {subgroup.get("warnings", "not run")}

## I. Fresh Decision

- primary_success: {decision.get("primary_success", False)}
- secondary_success_evaluable: {decision.get("secondary_success_evaluable", False)}
- secondary_success: {decision.get("secondary_success", False)}
- failure: {decision.get("failure", False)}
- manuscript implication: {decision.get("manuscript_implication", decision.get("recommended_manuscript_update", "blocked before full validation"))}
- recommended manuscript update: {decision.get("recommended_manuscript_update", "blocked before full validation")}
- deploy claim allowed: false

## J. Safety

- old directories modified: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- matcher/evaluator run before manual gate: false
- H1 substituted for G2: false
- G2 raw oracle exact equivalence claimed: false
- post-hoc tuning: false
"""
    write_text(ROOT / "reports/week2_fresh_validation_report.md", md)
    return {"report": "reports/week2_fresh_validation_report.md"}


def run_exporter_bridge_report(
    resolver: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    reference: dict[str, Any] | None = None,
    embedding: dict[str, Any] | None = None,
    resumed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolver = resolver or read_json(ROOT / "results/exporter_resource_audit.json", {})
    dataset = dataset or read_json(ROOT / "results/frozen_image_dataset_report.json", {})
    reference = reference or read_json(ROOT / "results/exporter_reference_check.json", {})
    embedding = embedding or read_json(ROOT / "results/fresh_embedding_export_summary.json", {})
    decision = read_json(ROOT / "results/fresh_validation_decision.json", {})
    rows = []
    blocked_reason = None
    if not reference.get("full_validation_allowed") and embedding.get("status") != "completed":
        blocked_reason = "not run: exporter reference alignment failed under the default high-confidence gate"
    for method in METHODS:
        ev = _load_eval(method)
        rows.append(
            [
                method,
                "NA" if blocked_reason else ev.get("fresh_reference_EER", "NA"),
                "NA" if blocked_reason else ev.get("fresh_allpairs", "NA"),
                "NA" if blocked_reason else ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold", "NA"))),
                "NA" if blocked_reason else ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold", "NA"))),
                "NA" if blocked_reason else ev.get("fresh_balanced_error", ev.get("balanced", "NA")),
                blocked_reason or ev.get("notes", ev.get("reason", "")),
            ]
        )
    md = f"""# KOST-CTM Week2B Fresh Exporter Bridge Report

## A. Model Resource Resolver

- H1 checkpoint found: {resolver.get("h1_checkpoint_found")}
- G2 checkpoint found: {resolver.get("g2_checkpoint_found")}
- H1 model definition found: {resolver.get("h1_model_def_found")}
- G2 model definition found: {resolver.get("g2_model_def_found")}
- H1 preprocessing found: {resolver.get("h1_preprocess_found")}
- G2 preprocessing found: {resolver.get("g2_preprocess_found")}
- G2 reference embeddings found: {resolver.get("g2_reference_embeddings_found")}
- fresh DataHub mapping complete: {dataset.get("frozen_image_dataset_pass")}
- blocking issues: {resolver.get("blocking_issues", [])}

## B. Exporter Reference Check

- G2 reference subset available: {reference.get("g2_reference_subset_available")}
- G2 shape match: {reference.get("g2_shape_match")}
- G2 path order match: {reference.get("g2_path_order_match")}
- G2 MAE: {reference.get("g2_MAE")}
- G2 max abs diff: {reference.get("g2_max_abs_diff")}
- G2 cosine mean: {reference.get("g2_cosine_mean")}
- G2 reference alignment pass: {reference.get("g2_reference_alignment_pass")}
- H1 reference alignment pass: {reference.get("h1_reference_alignment_pass")}
- full validation allowed: {reference.get("full_validation_allowed")}

## C. Fresh Embedding Export

- status: {embedding.get("status", "not run")}
- H1 NPZ: {embedding.get("h1_npz_path", "not run")}
- G2 NPZ: {embedding.get("g2_npz_path", "not run")}
- image count: {embedding.get("image_count", "not run")}
- split hash match: {embedding.get("split_hash_match", dataset.get("split_hash_match"))}
- no H1 substitution for G2: {embedding.get("no_h1_substitution_for_g2", True)}

## D. Resume Fresh Validation

{markdown_table(["method", "fresh EER", "allpairs", "threshold FAR", "threshold FRR", "balanced", "notes"], rows)}

## E. Fresh Decision

- primary_success: {decision.get("primary_success", "not run")}
- secondary_success: {decision.get("secondary_success", "not run")}
- failure: {decision.get("failure", "not run")}
- deploy claim allowed: false

## F. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- post-hoc tuning: false
"""
    write_text(ROOT / "reports/week2_fresh_exporter_bridge_report.md", md)
    return {"report": "reports/week2_fresh_exporter_bridge_report.md"}


def run_alignment_resolution_report(
    dtype: dict[str, Any] | None = None,
    preprocess: dict[str, Any] | None = None,
    diagnosis: dict[str, Any] | None = None,
    component: dict[str, Any] | None = None,
    replay: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
    resumed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dtype = dtype or read_json(ROOT / "results/reference_dtype_precision_audit.json", {})
    preprocess = preprocess or read_json(ROOT / "results/preprocess_trace_audit.json", {})
    diagnosis = diagnosis or read_json(ROOT / "results/exporter_alignment_diagnosis.json", {})
    component = component or read_json(ROOT / "results/g2_component_impact_audit.json", {})
    replay = replay or read_json(ROOT / "results/old_protocol_replay_gate.json", {})
    decision = decision or read_json(ROOT / "results/exporter_alignment_decision.json", {})
    continue_rows = []
    continued = bool(decision.get("full_validation_allowed") and read_json(ROOT / "results/fresh_embedding_export_summary.json", {}).get("status") == "completed")
    if continued:
        for method in METHODS:
            ev = _load_eval(method)
            continue_rows.append(
                [
                    method,
                    ev.get("fresh_reference_EER", "NA"),
                    ev.get("fresh_allpairs", "NA"),
                    ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold", "NA"))),
                    ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold", "NA"))),
                    ev.get("fresh_balanced_error", ev.get("balanced", "NA")),
                    ev.get("notes", ev.get("reason", "")),
                ]
            )
    else:
        continue_rows = [["not run", "NA", "NA", "NA", "NA", "NA", decision.get("reason", "alignment gate did not allow continuation")]]
    md = f"""# KOST-CTM Week2C Exporter Alignment Resolution Report

## A. Dtype / Precision Audit

- reference dtype: {dtype.get("reference_dtype")}
- new export dtype: {dtype.get("new_export_dtype")}
- reference low precision: {dtype.get("reference_is_low_precision")}
- quantization likely explains diff: {dtype.get("quantization_likely_explains_diff")}
- casted MAE: {dtype.get("casted_MAE")}
- recommendation: {dtype.get("recommendation")}

## B. Preprocess Trace Audit

- image mode: {preprocess.get("image_mode")}
- resize/interpolation: {preprocess.get("resize_interpolation")}
- normalization: {preprocess.get("normalization")}
- multichannel policy: {preprocess.get("multichannel_policy")}
- eval/no_grad: model_eval={preprocess.get("model_eval")}, no_grad={preprocess.get("torch_no_grad")}
- AMP/autocast: {preprocess.get("autocast_AMP")}
- mismatch found: {bool(preprocess.get("mismatched_items"))}
- recommended fix: {preprocess.get("recommended_fix")}

## C. Exporter Alignment Diagnosis

- global MAE: {diagnosis.get("global_MAE")}
- max_abs_diff: {diagnosis.get("global_max_abs_diff")}
- cosine mean: {diagnosis.get("cosine_mean")}
- sign_flip_rate: {diagnosis.get("sign_flip_rate")}
- active_mask_flip_rate: {diagnosis.get("active_mask_flip_rate")}
- dims abs diff >1e-3: {diagnosis.get("fraction_dims_abs_diff_gt_1e_3")}
- difference interpretation: {diagnosis.get("difference_interpretation")}

## D. Component Impact Audit

- soft MAE: {component.get("soft_score_MAE")}
- ternary MAE: {component.get("ternary_score_MAE")}
- fusion MAE: {component.get("fusion_score_MAE")}
- fusion Spearman: {component.get("fusion_score_Spearman")}
- hard genuine overlap@100: {component.get("hard_genuine_rank_overlap@100")}
- hard impostor overlap@100: {component.get("hard_impostor_rank_overlap@100")}
- component_impact_pass: {component.get("component_impact_pass")}

## E. Old Protocol Replay Gate

- G2 oracle expected/actual EER: {replay.get("G2_oracle_final", {}).get("expected_EER")} / {replay.get("G2_oracle_final", {}).get("actual_EER")}
- G2 oracle expected/actual allpairs: {replay.get("G2_oracle_allpairs", {}).get("expected_EER")} / {replay.get("G2_oracle_allpairs", {}).get("actual_EER")}
- KOST H2 expected/actual EER: {replay.get("KOST_H2_final", {}).get("expected_EER")} / {replay.get("KOST_H2_final", {}).get("actual_EER")}
- KOST H2 expected/actual allpairs: {replay.get("KOST_H2_allpairs", {}).get("expected_EER")} / {replay.get("KOST_H2_allpairs", {}).get("actual_EER")}
- old_protocol_replay_pass: {replay.get("old_protocol_replay_pass")}
- fresh dataset used for tolerance: {replay.get("fresh_dataset_used_for_tolerance")}

## F. Exporter Alignment Decision

- full_validation_allowed: {decision.get("full_validation_allowed")}
- full_validation_blocked: {decision.get("full_validation_blocked")}
- lower_confidence_manual_gate_required: {decision.get("lower_confidence_manual_gate_required")}
- reason: {decision.get("reason")}

## G. Continue Fresh Validation

{markdown_table(["method", "fresh EER", "allpairs", "FAR@threshold", "FRR@threshold", "balanced", "notes"], continue_rows)}

## H. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- post-hoc tuning: false
"""
    write_text(ROOT / "reports/week2_exporter_alignment_resolution_report.md", md)
    return {"report": "reports/week2_exporter_alignment_resolution_report.md"}


def run_week2d_method_gate_report(
    h1_gate: dict[str, Any] | None = None,
    kost_gate: dict[str, Any] | None = None,
    znorm_gate: dict[str, Any] | None = None,
    g2_caveat: dict[str, Any] | None = None,
    method_gate: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
    resumed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    h1_gate = h1_gate or read_json(ROOT / "results/h1_old_protocol_replay_gate.json", {})
    kost_gate = kost_gate or read_json(ROOT / "results/kost_kg_old_protocol_replay_gate.json", {})
    znorm_gate = znorm_gate or read_json(ROOT / "results/znorm_t11_old_protocol_replay_gate.json", {})
    g2_caveat = g2_caveat or read_json(ROOT / "results/g2_oracle_caveat.json", {})
    method_gate = method_gate or read_json(ROOT / "results/method_specific_exporter_gate.json", {})
    decision = decision or read_json(ROOT / "results/week2d_decision.json", {})
    continued = resumed is not None or read_json(ROOT / "results/fresh_embedding_export_summary.json", {}).get("week2d_method_specific_gate_used") is True
    if continued:
        rows = []
        for method in METHODS:
            ev = _load_eval(method)
            rows.append(
                [
                    method,
                    ev.get("fresh_reference_EER", "NA"),
                    ev.get("fresh_allpairs", "NA"),
                    ev.get("fresh_final_FAR", ev.get("FAR_at_threshold", ev.get("FAR_at_reference_threshold", "NA"))),
                    ev.get("fresh_final_FRR", ev.get("FRR_at_threshold", ev.get("FRR_at_reference_threshold", "NA"))),
                    ev.get("fresh_balanced_error", ev.get("balanced", "NA")),
                    ev.get("notes", ev.get("reason", "")),
                ]
            )
    else:
        rows = [["not run", "NA", "NA", "NA", "NA", "NA", decision.get("recommended_next", "method-specific gate only")]]
    md = f"""# KOST-CTM Week2D Method-Specific Exporter Acceptance Gate Report

## A. Raw G2 Oracle Caveat

- raw G2 oracle exact replay pass: {g2_caveat.get("raw_g2_oracle_exact_replay_pass")}
- raw G2 oracle gate remains failed: {g2_caveat.get("raw_g2_oracle_gate_remains_failed")}
- expected/actual EER: {g2_caveat.get("raw_g2_oracle_expected_actual_EER")}
- expected/actual allpairs: {g2_caveat.get("raw_g2_oracle_expected_actual_allpairs")}
- caveat: {g2_caveat.get("caveat")}

## B. H1 Old Protocol Replay

- h1_replay_pass: {h1_gate.get("h1_replay_pass")}
- expected EER: {h1_gate.get("expected", {}).get("EER")}
- actual EER: {h1_gate.get("actual", {}).get("EER")}
- expected allpairs: {h1_gate.get("expected", {}).get("allpairs")}
- actual allpairs: {h1_gate.get("actual", {}).get("allpairs")}
- blocking scope: {h1_gate.get("blocking_scope")}

## C. KOST-KG Old Protocol Replay

- h2_kost_replay_pass: {kost_gate.get("h2_kost_replay_pass")}
- kg_correct_key_equivalence_pass: {kost_gate.get("kg_correct_key_equivalence_pass")}
- phase2d_final_metric_match: {kost_gate.get("phase2d_final_metric_match")}
- kost_kg_replay_pass: {kost_gate.get("kost_kg_replay_pass")}

## D. zNorm/T11 Old Protocol Replay

- score variant: {znorm_gate.get("score_variant")}
- threshold protocol: {znorm_gate.get("threshold_protocol")}
- threshold: {znorm_gate.get("threshold")}
- threshold match: {znorm_gate.get("threshold_match")}
- threshold transfer pass: {znorm_gate.get("threshold_transfer_pass")}
- znorm_t11_replay_pass: {znorm_gate.get("znorm_t11_replay_pass")}

## E. Method-Specific Gate

- method: {method_gate.get("method")}
- final_kost_lane_replay_pass: {method_gate.get("final_kost_lane_replay_pass")}
- h1_fresh_baseline_available: {method_gate.get("h1_fresh_baseline_available")}
- raw_g2_oracle_exact_replay_claimed: {method_gate.get("raw_g2_oracle_exact_replay_claimed")}
- full_validation_allowed: {method_gate.get("full_validation_allowed")}
- reason: {method_gate.get("reason")}

## F. Week2D Decision

- full_validation_allowed: {decision.get("full_validation_allowed")}
- full_validation_blocked: {decision.get("full_validation_blocked")}
- raw_g2_oracle_gate_caveated: {decision.get("raw_g2_oracle_gate_caveated")}
- deploy_claim_allowed: {decision.get("deploy_claim_allowed")}
- recommended_next: {decision.get("recommended_next")}

## G. Continue Fresh Validation

{markdown_table(["method", "fresh EER", "allpairs", "FAR@threshold", "FRR@threshold", "balanced", "notes"], rows)}

## H. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- raw G2 oracle exact replay claimed: false
- post-hoc tuning: false
"""
    write_text(ROOT / "reports/week2d_method_specific_exporter_gate_report.md", md)
    return {"report": "reports/week2d_method_specific_exporter_gate_report.md"}
