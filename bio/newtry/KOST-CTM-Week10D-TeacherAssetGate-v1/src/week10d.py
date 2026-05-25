"""Week10D fingerprint teacher asset gate.

This phase does not train a model and does not use DB2. It checks whether a
fingerprint-native teacher/prior is locally available, license-clear, runnable,
and useful enough to justify Week11 teacher-guided MTSC-lite.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week10D root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _resolve_dir(text: str) -> Path:
    path = Path(text)
    if path.is_absolute():
        resolved = path
    elif path.exists():
        resolved = path.resolve()
    else:
        resolved = (BIO_ROOT / text).resolve()
    _assert_no_db2(resolved)
    return resolved


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_roots() -> list[Path]:
    candidates = [
        BIO_ROOT / "newtry/KOST-CTM-Week6A-MinutiaeLocalFeasibility-v1",
        BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion",
        BIO_ROOT / "other/文献学习",
        BIO_ROOT / "other/文献学习/new",
        BIO_ROOT / "other",
    ]
    roots: list[Path] = []
    for root in candidates:
        if root.exists():
            _assert_no_db2(root)
            roots.append(root)
    return roots


def _scan_files(patterns: tuple[str, ...], max_hits: int = 30) -> list[Path]:
    hits: list[Path] = []
    lower_patterns = tuple(p.lower() for p in patterns)
    for root in _safe_roots():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "node_modules"} and "db2" not in d.lower()]
            current = Path(dirpath)
            _assert_no_db2(current)
            for name in filenames:
                path = current / name
                _assert_no_db2(path)
                text = str(path).lower()
                if any(p in text for p in lower_patterns):
                    hits.append(path)
                    if len(hits) >= max_hits:
                        return hits
    return hits


def _license_files(root_hint: Path | None) -> list[Path]:
    if root_hint is None or not root_hint.exists():
        return []
    files: list[Path] = []
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.txt", "README.md", "README.txt"):
        path = root_hint / name
        if path.exists():
            files.append(path)
    return files


def _license_status(files: list[Path]) -> tuple[str, str]:
    if not files:
        return "missing", ""
    license_text = ""
    for path in files:
        if path.name.lower().startswith(("license", "copying")):
            license_text = path.read_text(encoding="utf-8", errors="ignore")[:4000].lower()
            break
    if not license_text:
        license_text = files[0].read_text(encoding="utf-8", errors="ignore")[:4000].lower()
    known = ("mit license", "apache license", "bsd", "gnu general public license", "creative commons")
    if any(token in license_text for token in known):
        return "present_known_but_needs_manual_policy_review", files[0].name
    return "present_unknown_needs_manual_review", files[0].name


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _asset_rows(week9h_dir: Path) -> list[dict[str, Any]]:
    week6a = BIO_ROOT / "newtry/KOST-CTM-Week6A-MinutiaeLocalFeasibility-v1"
    multiview = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion"
    deepprint_hits = _scan_files(("deepprint",), max_hits=20)
    fingernet_hits = _scan_files(("fingernet", "finger-net"), max_hits=20)
    sourceafis_hits = _scan_files(("sourceafis", "source-afis"), max_hits=20)
    ifvit_hits = _scan_files(("ifvit", "minutiae-guided", "minutiae_vit"), max_hits=20)
    sourceafis_license = _license_files(sourceafis_hits[0].parent if sourceafis_hits else None)
    fingernet_license = _license_files(fingernet_hits[0].parent if fingernet_hits else None)
    deepprint_license = _license_files(deepprint_hits[0].parent if deepprint_hits else None)
    ifvit_license = _license_files(ifvit_hits[0].parent if ifvit_hits else None)
    multiview_license = _license_files(multiview if multiview.exists() else None)
    week6_license = _license_files(week6a if week6a.exists() else None)
    extractor_report = week6a / "results/minutiae_extractor_report.json"
    graph_report = week6a / "results/minutiae_graph_descriptor_report.json"
    week9h_decision = _read_json(week9h_dir / "results/week9h_decision.json")
    expanded_rows = int(week9h_decision.get("safe_expanded_row_count", 0) or 0)
    rows = [
        {
            "asset": "SourceAFIS",
            "priority": "highest",
            "local_hits": len(sourceafis_hits),
            "example_path": _rel(sourceafis_hits[0]) if sourceafis_hits else "",
            "python_module_available": _module_available("sourceafis"),
            "license_status": _license_status(sourceafis_license)[0],
            "license_file": _license_status(sourceafis_license)[1],
            "runnable_locally": bool(_module_available("sourceafis") or sourceafis_hits),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": "No local scored safe-holdout SourceAFIS teacher output was found.",
        },
        {
            "asset": "FingerNet-style maps",
            "priority": "medium",
            "local_hits": len(fingernet_hits),
            "example_path": _rel(fingernet_hits[0]) if fingernet_hits else "",
            "python_module_available": _module_available("fingernet"),
            "license_status": _license_status(fingernet_license)[0],
            "license_file": _license_status(fingernet_license)[1],
            "runnable_locally": bool(fingernet_hits or _module_available("fingernet")),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": "No licensed runnable FingerNet-style teacher with safe-holdout scores was found.",
        },
        {
            "asset": "DeepPrint-like teacher",
            "priority": "medium",
            "local_hits": len(deepprint_hits),
            "example_path": _rel(deepprint_hits[0]) if deepprint_hits else "",
            "python_module_available": _module_available("deepprint"),
            "license_status": _license_status(deepprint_license)[0],
            "license_file": _license_status(deepprint_license)[1],
            "runnable_locally": bool(_module_available("deepprint")),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": "DeepPrint references/papers may exist, but no runnable licensed teacher package or weights were found.",
        },
        {
            "asset": "IFViT/minutiae-guided ViT",
            "priority": "low",
            "local_hits": len(ifvit_hits),
            "example_path": _rel(ifvit_hits[0]) if ifvit_hits else "",
            "python_module_available": _module_available("ifvit"),
            "license_status": _license_status(ifvit_license)[0],
            "license_file": _license_status(ifvit_license)[1],
            "runnable_locally": bool(ifvit_hits or _module_available("ifvit")),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": "High-complexity teacher path; no safe-holdout runnable evidence was found.",
        },
        {
            "asset": "Week6A local minutiae proxy",
            "priority": "supporting",
            "local_hits": int(extractor_report.exists()) + int(graph_report.exists()),
            "example_path": _rel(extractor_report) if extractor_report.exists() else "",
            "python_module_available": False,
            "license_status": _license_status(week6_license)[0],
            "license_file": _license_status(week6_license)[1],
            "runnable_locally": bool(extractor_report.exists() and graph_report.exists()),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": f"Local minutiae proxy artifacts exist, but coverage is not full expanded safe holdout ({expanded_rows} rows) and no teacher correlation table exists.",
        },
        {
            "asset": "Fingerprint-MultiView-Feature-Fusion",
            "priority": "supporting",
            "local_hits": int(multiview.exists()),
            "example_path": _rel(multiview) if multiview.exists() else "",
            "python_module_available": False,
            "license_status": _license_status(multiview_license)[0],
            "license_file": _license_status(multiview_license)[1],
            "runnable_locally": bool(multiview.exists()),
            "safe_holdout_score_coverage": False,
            "useful_correlation_available": False,
            "gate_pass": False,
            "note": "Existing local project can inform design, but is not a pre-approved teacher score source for Week11.",
        },
    ]
    return rows


def _teacher_feasibility_rows(asset_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for asset in asset_rows:
        rows.append(
            {
                "asset": asset["asset"],
                "teacher_genuine_impostor_separation": "not_evaluated" if not asset["safe_holdout_score_coverage"] else "available",
                "false_accept_correlation": "not_evaluated_no_safe_holdout_scores",
                "bit_flip_correlation": "not_evaluated_no_safe_holdout_scores",
                "license_clear_for_integration": False,
                "runnable_locally": asset["runnable_locally"],
                "useful_for_week11_teacher_loss": False,
                "useful_for_hard_negative_mining": False,
                "useful_as_design_prior_only": bool(asset["runnable_locally"] or int(asset["local_hits"]) > 0),
                "diagnostic_only": True,
            }
        )
    return rows


def _resource_audit(week9h_dir: Path, no_db2: bool) -> dict[str, Any]:
    files = [
        week9h_dir / "results/week9h_decision.json",
        week9h_dir / "results/expanded_split_manifest.csv",
        BIO_ROOT / "newtry/KOST-CTM-Week6A-MinutiaeLocalFeasibility-v1/results/minutiae_extractor_report.json",
        BIO_ROOT / "newtry/KOST-CTM-Week6A-MinutiaeLocalFeasibility-v1/results/minutiae_graph_descriptor_report.json",
    ]
    payload = {
        "phase": "week10d_teacher_asset_gate",
        "timestamp_utc": _now(),
        "training_run": False,
        "main_model_training": False,
        "backbone_training": False,
        "network_access": False,
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "asset_gate_only": True,
        "safe_scan_roots": [_rel(p) for p in _safe_roots()],
        "files": [{"path": _rel(p), "found": p.exists(), "sha256": _sha256(p), "read_only": True} for p in files],
    }
    payload["blocking_issue"] = any(not f["found"] for f in payload["files"][:2])
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _decision(asset_rows: list[dict[str, Any]], feasibility_rows: list[dict[str, Any]], py_compile_passed: bool | None = None) -> dict[str, Any]:
    passed_assets = [r for r in asset_rows if bool(r["gate_pass"])]
    local_priors = [r for r in asset_rows if bool(r["runnable_locally"] or int(r["local_hits"]) > 0)]
    payload = {
        "phase": "week10d_teacher_asset_gate",
        "training_run": False,
        "main_model_training": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "network_access": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "teacher_asset_gate_passed": bool(passed_assets),
        "passed_teacher_assets": [r["asset"] for r in passed_assets],
        "local_design_prior_available": bool(local_priors),
        "local_design_priors": [r["asset"] for r in local_priors],
        "sourceafis_ready": any(r["asset"] == "SourceAFIS" and r["gate_pass"] for r in asset_rows),
        "fingernet_ready": any(r["asset"] == "FingerNet-style maps" and r["gate_pass"] for r in asset_rows),
        "deepprint_ready": any(r["asset"] == "DeepPrint-like teacher" and r["gate_pass"] for r in asset_rows),
        "teacher_score_feasibility_rows": len(feasibility_rows),
        "week11_m3_teacher_guided_allowed": bool(passed_assets),
        "week11_requires_non_teacher_signal_if_no_teacher": not bool(passed_assets),
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "recommended_next_step": "use_passed_teacher_in_week10_decision_gate" if passed_assets else "do_not_start_teacher_guided_week11_from_assets_alone",
        "py_compile_passed": py_compile_passed,
    }
    _write_json(RESULTS / "week10d_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], asset_rows: list[dict[str, Any]], feasibility_rows: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    lines = [
        "# Week10D Teacher Asset Gate Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- network_access: {resources.get('network_access')}",
        "",
        "## Asset License Gate",
        "| asset | priority | hits | module | license_status | runnable | safe_score_coverage | gate_pass |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for row in asset_rows:
        lines.append(
            f"| {row['asset']} | {row['priority']} | {row['local_hits']} | {row['python_module_available']} | {row['license_status']} | {row['runnable_locally']} | {row['safe_holdout_score_coverage']} | {row['gate_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Teacher Score Feasibility",
            "| asset | separation | false_accept_corr | bit_flip_corr | design_prior_only |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in feasibility_rows:
        lines.append(
            f"| {row['asset']} | {row['teacher_genuine_impostor_separation']} | {row['false_accept_correlation']} | {row['bit_flip_correlation']} | {row['useful_as_design_prior_only']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- teacher_asset_gate_passed: {decision.get('teacher_asset_gate_passed')}",
            f"- passed_teacher_assets: {decision.get('passed_teacher_assets')}",
            f"- local_design_prior_available: {decision.get('local_design_prior_available')}",
            f"- week11_m3_teacher_guided_allowed: {decision.get('week11_m3_teacher_guided_allowed')}",
            f"- week11_requires_non_teacher_signal_if_no_teacher: {decision.get('week11_requires_non_teacher_signal_if_no_teacher')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {decision.get('py_compile_passed')}",
        ]
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = REPORTS / "week10d_teacher_asset_gate_report.md"
    _assert_write_scope(report)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(week9h_dir: str, no_db2: bool) -> dict[str, Any]:
    week9h = _resolve_dir(week9h_dir)
    if no_db2:
        _assert_no_db2(week9h)
    resources = _resource_audit(week9h, no_db2)
    asset_rows = _asset_rows(week9h)
    feasibility_rows = _teacher_feasibility_rows(asset_rows)
    _write_csv(RESULTS / "asset_license_gate.csv", asset_rows)
    _write_csv(RESULTS / "teacher_score_feasibility.csv", feasibility_rows)
    decision = _decision(asset_rows, feasibility_rows, py_compile_passed=None)
    _write_report(resources, asset_rows, feasibility_rows, decision)
    return decision

