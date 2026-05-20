from __future__ import annotations


def classify_bottleneck(row: dict, guard: dict) -> str:
    feature_bad = float(row.get("feature_eer", 1.0)) >= 0.08
    z_bad = float(row.get("z_eer", 1.0)) >= 0.08
    binary_bad = float(row.get("allpairs_eer", 1.0)) >= float(guard.get("raw_allpairs_eer", 0.0927801724137931))
    overlap_bad = float(row.get("overlap_proxy", 1.0)) >= float(guard.get("raw_overlap_proxy", 0.056689453124999956))
    if feature_bad:
        return "feature_space_limited"
    if not feature_bad and z_bad:
        return "hash_projection_limited"
    if not z_bad and (binary_bad or overlap_bad):
        return "binarization_loss_dominant"
    if not binary_bad and overlap_bad:
        return "ctm_selection_limited"
    return "mixed"
