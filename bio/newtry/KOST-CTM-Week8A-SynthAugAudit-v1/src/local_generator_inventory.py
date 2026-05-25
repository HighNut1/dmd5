"""Inventory local synthetic fingerprint generator assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, rel, write_csv, write_json

GENERATOR_KEYWORDS = [
    "printsgan",
    "synthetic-latent-fingerprint-generator",
    "fpgan-control",
    "genprint",
    "impose",
    "fingerprint-synthesis",
    "fingerprint_synthesis",
    "synthfinger",
    "synth-finger",
    "fingerprintgan",
    "fingerprint-gan",
    "controlnet",
    "diffusion",
    "latent-fingerprint",
]


def _skip(path: Path, config: dict[str, Any]) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        pass
    text = str(path)
    return any(fragment in text for fragment in config.get("inventory", {}).get("skip_path_fragments", []))


def _probe_dir(path: Path) -> dict[str, bool]:
    if path.is_file():
        d = path.parent
    else:
        d = path
    files = list(d.glob("*"))
    names = [p.name.lower() for p in files]
    return {
        "code_present": any(n.endswith((".py", ".ipynb", ".sh")) for n in names),
        "weights_present": any(n.endswith((".pth", ".pt", ".ckpt", ".safetensors", ".onnx")) for n in names),
        "readme_present": any(n.startswith("readme") for n in names),
        "license_present": any("license" in n or n in {"copying", "notice"} for n in names),
    }


def _modality_guess(text: str) -> str:
    t = text.lower()
    if "latent" in t:
        return "latent"
    if "contactless" in t:
        return "contactless"
    if "rolled" in t:
        return "rolled"
    if "slap" in t:
        return "slap"
    if "plain" in t:
        return "plain"
    return "unknown"


def run(config: dict[str, Any]) -> list[dict[str, Any]]:
    max_hits = int(config.get("inventory", {}).get("max_hits_per_kind", 200))
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root_value in config.get("inventory", {}).get("search_roots", ["."]):
        root = (BIO_ROOT / root_value).resolve()
        for path in root.rglob("*"):
            if len(hits) >= max_hits:
                break
            if _skip(path, config):
                continue
            low = str(path.relative_to(BIO_ROOT)).lower()
            keyword = next((k for k in GENERATOR_KEYWORDS if k in low), None)
            if not keyword:
                continue
            asset_root = path if path.is_dir() else path.parent
            key = str(asset_root.resolve())
            if key in seen:
                continue
            seen.add(key)
            probes = _probe_dir(asset_root)
            hits.append(
                {
                    "asset": keyword,
                    "path": rel(asset_root),
                    **probes,
                    "modality_guess": _modality_guess(low),
                    "notes": "local keyword match; not executed",
                }
            )
    fieldnames = ["asset", "path", "code_present", "weights_present", "readme_present", "license_present", "modality_guess", "notes"]
    write_csv(ROOT / "results/local_generator_inventory.csv", hits, fieldnames)
    write_json(ROOT / "results/local_generator_inventory.json", {"assets": hits, "count": len(hits), "DB2_accessed": False})
    return hits
