"""Local tool availability audit without downloads or activation."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, markdown_table, rel, write_json, write_text


def _import_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _find_limited(patterns: list[str], roots: list[Path], limit: int = 20) -> list[str]:
    found: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            try:
                for path in root.rglob(pattern):
                    found.append(rel(path))
                    if len(found) >= limit:
                        return found
            except OSError:
                continue
    return found


def _opencv_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "cv2_available": False,
        "opencv_version": None,
        "opencv_orb_available": False,
        "opencv_sift_available": False,
        "opencv_hog_available": False,
    }
    if not _import_available("cv2"):
        return status
    import cv2  # type: ignore

    status["cv2_available"] = True
    status["opencv_version"] = getattr(cv2, "__version__", None)
    status["opencv_orb_available"] = hasattr(cv2, "ORB_create")
    status["opencv_sift_available"] = hasattr(cv2, "SIFT_create")
    status["opencv_hog_available"] = hasattr(cv2, "HOGDescriptor")
    return status


def run(config: dict[str, Any]) -> dict[str, Any]:
    search_roots = []
    for p in config.get("tool_search_roots", ["tools", "external", "third_party"]):
        path = Path(p)
        search_roots.append(path if path.is_absolute() else BIO_ROOT / path)

    mindtct = shutil.which("mindtct")
    nfiq = shutil.which("nfiq")
    bozorth3 = shutil.which("bozorth3")
    sourceafis_cmd = shutil.which("sourceafis")

    sourceafis_py = _import_available("sourceafis")
    sourceafis_jars = _find_limited(["*sourceafis*.jar", "*SourceAFIS*.jar"], search_roots)
    license_files = _find_limited(["LICENSE*", "README*", "COPYING*"], search_roots, limit=30)

    opencv = _opencv_status()
    skimage_lbp = False
    if _import_available("skimage.feature"):
        try:
            from skimage.feature import local_binary_pattern  # noqa: F401

            skimage_lbp = True
        except Exception:
            skimage_lbp = False

    payload = {
        "mindtct_available": bool(mindtct),
        "mindtct_path": mindtct,
        "nfiq_available": bool(nfiq),
        "nfiq_path": nfiq,
        "bozorth3_available": bool(bozorth3),
        "bozorth3_path": bozorth3,
        "sourceafis_available": bool(sourceafis_py or sourceafis_jars or sourceafis_cmd),
        "sourceafis_python_import_available": sourceafis_py,
        "sourceafis_command_path": sourceafis_cmd,
        "sourceafis_jars": sourceafis_jars,
        "opencv_orb_available": bool(opencv["opencv_orb_available"]),
        "opencv_sift_available": bool(opencv["opencv_sift_available"]),
        "opencv_hog_available": bool(opencv["opencv_hog_available"]),
        "opencv": opencv,
        "skimage_lbp_available": skimage_lbp,
        "scipy_available": _import_available("scipy"),
        "sklearn_available": _import_available("sklearn"),
        "license_files_found": license_files,
        "license_confirmation_required": bool(mindtct or nfiq or bozorth3 or sourceafis_py or sourceafis_jars or sourceafis_cmd),
        "recommended_tool_path": "opencv_orb_pure_python_default"
        if opencv["opencv_orb_available"]
        else "tooling_blocked_no_default_local_route",
        "downloads_attempted": False,
        "external_tools_activated": False,
    }
    write_json(ROOT / "results/tool_availability_audit.json", payload)

    rows = [
        ["MINDTCT", payload["mindtct_available"], payload.get("mindtct_path") or ""],
        ["NFIQ", payload["nfiq_available"], payload.get("nfiq_path") or ""],
        ["BOZORTH3", payload["bozorth3_available"], "never auto-used"],
        ["SourceAFIS", payload["sourceafis_available"], payload.get("sourceafis_command_path") or "python/jar audit only"],
        ["OpenCV ORB", payload["opencv_orb_available"], opencv.get("opencv_version") or ""],
        ["OpenCV SIFT", payload["opencv_sift_available"], ""],
        ["skimage LBP", payload["skimage_lbp_available"], ""],
    ]
    report = "# Tool Availability Audit\n\n"
    report += markdown_table(["tool", "available", "path_or_note"], rows)
    report += "\n\nNo downloads were attempted. BOZORTH3 is not used automatically.\n"
    write_text(ROOT / "reports/tool_availability_audit.md", report)
    return payload
