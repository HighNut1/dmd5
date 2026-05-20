from __future__ import annotations

from typing import Any

from .load_datahub import RESULTS_DIR, write_csv, write_json


def _profile_by_name(profiles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["manifest_name"]: row for row in profiles}


def _count(profiles: dict[str, dict[str, Any]], name: str, field: str, default: Any = 0) -> Any:
    return profiles.get(name, {}).get(field, default)


def _has_risk(risk_rows: list[dict[str, Any]], component_substr: str, levels: set[str]) -> bool:
    for row in risk_rows:
        if component_substr in str(row.get("component", "")) and row.get("risk_level") in levels:
            return True
    return False


def build_experiment_matrix(
    context: dict[str, Any],
    profiles: list[dict[str, Any]],
    smoke: dict[str, Any],
    risk_rows: list[dict[str, Any]],
    leakage: dict[str, Any],
    r0: dict[str, Any],
    label_summary: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    p = _profile_by_name(profiles)
    datahub_ready = (
        context["input_audit"].get("datahub_found")
        and context["input_audit"].get("required_manifests_found")
        and context["input_audit"].get("adapters_found")
        and context["input_audit"].get("validation_passed")
    )
    r0_pass = bool(r0.get("r0_datahub_replay_passed"))
    smoke_pass = bool(smoke.get("passed"))
    leakage_free = bool(leakage.get("fvc2004_test_leakage_free"))
    rawbinary_requires = _has_risk(risk_rows, "RawBinary", {"high", "medium"})
    ctm_requires = _has_risk(risk_rows, "CTM", {"high", "medium"}) or _has_risk(risk_rows, "chaotic_system", {"high", "medium"})
    external_supervised_ok = (
        datahub_ready
        and leakage_free
        and _count(p, "external_supervised_train_split", "image_count") > 0
        and "NIST14" not in str(_count(p, "external_supervised_train_split", "dataset_name_distribution", {}))
    )
    external_ssl_ok = datahub_ready and smoke_pass and leakage_free and _count(p, "external_ssl_train_split", "image_count") > 0
    current_manifest_ok = datahub_ready and _count(p, "fvc2004_current_finetune_train", "readable_prior_count") == _count(p, "fvc2004_current_finetune_train", "image_count")
    ofg_ok = current_manifest_ok and r0_pass and smoke_pass

    rows = [
        {
            "experiment": "current_final_d4_eval",
            "data_manifest": "manifests/splits/fvc2004_current_final_test.csv",
            "adapter": "standard_rgb_dataset",
            "purpose": "final eval only",
            "image_count": _count(p, "fvc2004_current_final_test", "image_count"),
            "unique_global_fingers": _count(p, "fvc2004_current_final_test", "unique_global_fingers"),
            "num_classes_needed": _count(p, "fvc2004_current_final_test", "num_classes_needed"),
            "ready": bool(datahub_ready and r0_pass),
            "blocking_or_required_action": "ready" if datahub_ready and r0_pass else "R0 DataHub replay must pass before treating Final-D4 as aligned.",
        },
        {
            "experiment": "current_fvc2004_finetune",
            "data_manifest": "manifests/splits/fvc2004_current_finetune_train.csv",
            "adapter": "standard_rgb_dataset or ofg_prior_dataset",
            "purpose": "current protocol fine-tune",
            "image_count": _count(p, "fvc2004_current_finetune_train", "image_count"),
            "unique_global_fingers": _count(p, "fvc2004_current_finetune_train", "unique_global_fingers"),
            "num_classes_needed": _count(p, "fvc2004_current_finetune_train", "num_classes_needed"),
            "ready": bool(current_manifest_ok and smoke_pass),
            "blocking_or_required_action": "ready" if current_manifest_ok and smoke_pass else "Fix manifest/prior/adapter smoke issues.",
        },
        {
            "experiment": "ofg_v1_clean_ablation",
            "data_manifest": "fvc2004_current_finetune_train + fvc2004_current_final_test",
            "adapter": "ofg_prior_dataset",
            "purpose": "validate prior injection",
            "image_count": _count(p, "fvc2004_current_finetune_train", "image_count") + _count(p, "fvc2004_current_final_test", "image_count"),
            "unique_global_fingers": _count(p, "fvc2004_current_finetune_train", "unique_global_fingers") + _count(p, "fvc2004_current_final_test", "unique_global_fingers"),
            "num_classes_needed": _count(p, "fvc2004_current_finetune_train", "num_classes_needed"),
            "ready": bool(ofg_ok),
            "blocking_or_required_action": "ready" if ofg_ok else "Blocked if R0 replay fails or OFG adapter smoke fails.",
        },
        {
            "experiment": "external_supervised_pretrain",
            "data_manifest": "external_supervised_train_split + external_supervised_val_split",
            "adapter": "standard_rgb_dataset or ofg_prior_dataset",
            "purpose": "FVC2002/FVC2006 supervised pretrain",
            "image_count": _count(p, "external_supervised_train_split", "image_count") + _count(p, "external_supervised_val_split", "image_count"),
            "unique_global_fingers": _count(p, "external_supervised_train_split", "unique_global_fingers") + _count(p, "external_supervised_val_split", "unique_global_fingers"),
            "num_classes_needed": label_summary.get("external_supervised_combined", {}).get("num_classes_needed_if_using_global_label_int", 0),
            "ready": bool(external_supervised_ok),
            "blocking_or_required_action": "Use computed num_classes/remap; final-test leakage is clear." if external_supervised_ok else "Fix leakage or supervised manifest composition.",
        },
        {
            "experiment": "external_ssl_pretrain",
            "data_manifest": "external_ssl_train_split.csv",
            "adapter": "ssl_pair_dataset",
            "purpose": "SSL/prior pretrain, includes NIST14",
            "image_count": _count(p, "external_ssl_train_split", "image_count"),
            "unique_global_fingers": _count(p, "external_ssl_train_split", "unique_global_fingers"),
            "num_classes_needed": 0,
            "ready": bool(external_ssl_ok),
            "blocking_or_required_action": "ready; prior is disabled for augmented SSL views" if external_ssl_ok else "Fix SSL adapter or leakage issue.",
        },
        {
            "experiment": "nist14_supervised",
            "data_manifest": "none",
            "adapter": "none",
            "purpose": "should not run",
            "image_count": 0,
            "unique_global_fingers": 0,
            "num_classes_needed": 0,
            "ready": False,
            "blocking_or_required_action": "forbidden: NIST14 identity/finger metadata is not reliable in this audit.",
        },
        {
            "experiment": "old_rawbinary_experiment_with_datahub",
            "data_manifest": "fvc2004_current_finetune_train or external_supervised_train_split",
            "adapter": "standard_rgb_dataset",
            "purpose": "RawBinary/ResNet34/hash-head integration",
            "image_count": _count(p, "fvc2004_current_finetune_train", "image_count"),
            "unique_global_fingers": _count(p, "fvc2004_current_finetune_train", "unique_global_fingers"),
            "num_classes_needed": _count(p, "fvc2004_current_finetune_train", "num_classes_needed"),
            "ready": bool(datahub_ready and not rawbinary_requires),
            "blocking_or_required_action": "Resolve hardcoded path/num_classes/parser findings before old-code integration." if rawbinary_requires else "ready",
        },
        {
            "experiment": "old_ctm_eval_with_datahub",
            "data_manifest": "fvc2004_current_final_test.csv",
            "adapter": "standard_rgb_dataset or exported embeddings npz",
            "purpose": "CTM / Final-D4 evaluation",
            "image_count": _count(p, "fvc2004_current_final_test", "image_count"),
            "unique_global_fingers": _count(p, "fvc2004_current_final_test", "unique_global_fingers"),
            "num_classes_needed": 0,
            "ready": bool(r0_pass and not ctm_requires),
            "blocking_or_required_action": "R0 replay must pass; old CTM configs also contain hardcoded paths/config assumptions." if ctm_requires or not r0_pass else "ready",
        },
    ]
    recommendation = {
        "datahub_ready": bool(datahub_ready),
        "r0_datahub_replay_passed": r0_pass,
        "ofg_v1_clean_ablation_ready": bool(ofg_ok),
        "external_supervised_pretrain_ready": bool(external_supervised_ok),
        "external_ssl_pretrain_ready": bool(external_ssl_ok),
        "current_final_d4_eval_ready": bool(datahub_ready and r0_pass),
        "old_rawbinary_requires_code_changes": bool(rawbinary_requires),
        "old_ctm_requires_code_changes": bool(ctm_requires),
        "nist14_supervised_forbidden": True,
        "fvc2004_test_leakage_free": leakage_free,
        "recommended_next_step": "Run OFG-v1 clean ablation first." if ofg_ok else "Do not start OFG-v1 until the blocking R0/DataHub replay or code integration issues are resolved.",
    }
    write_csv(
        RESULTS_DIR / "experiment_compatibility_matrix.csv",
        rows,
        ["experiment", "data_manifest", "adapter", "purpose", "image_count", "unique_global_fingers", "num_classes_needed", "ready", "blocking_or_required_action"],
    )
    write_json(RESULTS_DIR / "experiment_data_recommendation.json", recommendation)
    return rows, recommendation

