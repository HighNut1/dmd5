"""Local asset rescan without downloads or execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, rel, skip_path, write_csv, write_json

CATEGORIES = {
    "generator": ["impose", "printsgan", "synthetic", "synfing", "fingerprint-generator", "fpgan", "latent-fingerprint"],
    "enhancer": ["enhancer", "fpenhancer", "ulprint", "fingerprint-enhancement"],
    "fixed_length_extractor": ["deepprint", "fixed-length", "fixed_length", "extractor", "embedding"],
    "dense_descriptor": ["flare", "fdd", "dense-descriptor", "dense_descriptor", "descriptor"],
    "external_downloaded_asset": ["external", "download", "pretrained", "weights"],
}


def _probe(root: Path) -> dict[str, Any]:
    try:
        files = list(root.iterdir()) if root.is_dir() else [root]
    except OSError:
        files = []
    names = [p.name.lower() for p in files]
    return {
        "code_present": any(n.endswith((".py", ".ipynb", ".sh", ".cpp", ".c", ".h")) for n in names),
        "weights_present": any(n.endswith((".pth", ".pt", ".ckpt", ".safetensors", ".onnx", ".pb")) for n in names),
        "license_present": any("license" in n or n in {"copying"} for n in names),
        "notice_present": any("notice" in n for n in names),
        "readme_present": any(n.startswith("readme") for n in names),
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    max_hits = int(config.get("inventory", {}).get("max_hits_per_kind", 250))
    skip_fragments = config.get("inventory", {}).get("skip_path_fragments", [])
    rows: list[dict[str, Any]] = []
    license_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root_value in config.get("inventory", {}).get("search_roots", ["."]):
        root = (BIO_ROOT / root_value).resolve()
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if len(rows) >= max_hits:
                break
            if skip_path(path, skip_fragments):
                continue
            low = str(path.relative_to(BIO_ROOT)).lower()
            if path.is_file() and ("license" in path.name.lower() or path.name.lower() in {"copying", "notice"}):
                license_rows.append({"path": rel(path), "kind": "notice" if "notice" in path.name.lower() else "license", "read": False})
            matches = [(cat, kw) for cat, kws in CATEGORIES.items() for kw in kws if kw in low]
            if not matches:
                continue
            asset_root = path if path.is_dir() else path.parent
            key = str(asset_root.resolve())
            if key in seen:
                continue
            seen.add(key)
            category, keyword = matches[0]
            rows.append(
                {
                    "asset": asset_root.name,
                    "category": category,
                    "matched_keyword": keyword,
                    "path": rel(asset_root),
                    **_probe(asset_root),
                    "executed": False,
                    "downloaded": False,
                    "DB2_accessed": False,
                    "notes": "local path/name scan only",
                }
            )
    fieldnames = ["asset", "category", "matched_keyword", "path", "code_present", "weights_present", "license_present", "notice_present", "readme_present", "executed", "downloaded", "DB2_accessed", "notes"]
    write_csv(ROOT / "asset_candidates/local_asset_inventory.csv", rows, fieldnames)
    payload = {"assets": rows, "local_license_files": license_rows[:500], "count": len(rows), "license_file_count": len(license_rows), "DB2_accessed": False, "external_download_performed": False}
    write_json(ROOT / "results/local_asset_rescan.json", payload)
    return payload
