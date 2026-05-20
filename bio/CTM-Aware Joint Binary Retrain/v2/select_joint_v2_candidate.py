"""Candidate selection priority for v2."""
PRIORITY = [
    "strong_real_joint_success",
    "moderate_real_joint_success",
    "strict_deploy",
    "effective_real_joint_progress",
    "progress_repairable",
    "ctm_improved_but_geometry_failed",
    "not_candidate",
    "proxy_not_acceptable_for_v2",
    "unsafe_progress",
]
