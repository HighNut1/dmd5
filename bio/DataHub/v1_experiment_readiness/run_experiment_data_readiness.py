from __future__ import annotations

from src.adapter_smoke import run_adapter_smoke
from src.experiment_matrix import build_experiment_matrix
from src.label_space_audit import audit_label_space
from src.leakage_recheck import leakage_recheck
from src.load_datahub import load_datahub_context
from src.manifest_profile import profile_manifests
from src.r0_datahub_replay_check import run_r0_datahub_replay
from src.reporting import write_final_report
from src.scan_existing_experiments import scan_existing_experiments


def main() -> None:
    context = load_datahub_context()
    profiles, _profile_label_summary = profile_manifests(context["manifests"])
    label_summary = audit_label_space(context["manifests"])
    smoke = run_adapter_smoke(context["manifests"], context["adapters"])
    _matches, risk_rows = scan_existing_experiments()
    leakage = leakage_recheck(context["manifests"])
    r0 = run_r0_datahub_replay(context["manifests"])
    matrix, recommendation = build_experiment_matrix(context, profiles, smoke, risk_rows, leakage, r0, label_summary)
    write_final_report(context, profiles, smoke, risk_rows, leakage, r0, matrix, recommendation, label_summary)


if __name__ == "__main__":
    main()

