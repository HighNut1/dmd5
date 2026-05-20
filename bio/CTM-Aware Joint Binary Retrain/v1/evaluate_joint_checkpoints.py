from __future__ import annotations

def role_is_progress(role):
    return role in {"strong_joint_success", "moderate_joint_success", "strict_deploy", "effective_joint_progress", "progress_repairable"}
