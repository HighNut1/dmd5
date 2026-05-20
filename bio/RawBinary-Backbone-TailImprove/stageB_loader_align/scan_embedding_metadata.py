from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from embedding_loader import build_npz_audit, load_embedding_npz
from safety_utils import BIO_ROOT, REPO_ROOT, RESULTS_DIR, canonical_path_text, read_json, resolve_repo_relative_hint, write_json


KEYWORDS = [
    "checkpoint",
    "checkpoint_path",
    "source_checkpoint",
    "model_path",
    "model_name",
    "train_script",
    "extract_script",
    "dataset_root",
    "data_root",
    "embedding_source",
    "run_name",
    "iter2",
    "mix",
    "hardmine",
    "te_l020",
    "m030",
    "pa05",
    "pb8",
    "lr1e6",
]

TEXT_PATTERNS = ("*.json", "*.txt", "*.yaml", "*.yml", "*.csv", "README*")


def _metadata_files(root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in TEXT_PATTERNS:
        found.update(root.glob(pattern))
    return sorted(path for path in found if path.is_file())


def _flatten_json(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _flatten_json(next_prefix, item, output)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            next_prefix = f"{prefix}[{index}]"
            _flatten_json(next_prefix, item, output)
    else:
        output[prefix] = value


def _extract_candidate_paths(text: str) -> list[str]:
    pattern = re.compile(r"(?P<path>(?:/root/[^\"'\s]+|bio/[^\"'\s]+)[^\s\"']*)")
    return sorted(set(match.group("path").rstrip(",") for match in pattern.finditer(text)))


def _canonicalize_paths(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        resolved = resolve_repo_relative_hint(value)
        text = canonical_path_text(resolved) if str(resolved) else str(resolved)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def run_embedding_metadata_audit(baseline_embedding_dir: str | Path) -> dict[str, Any]:
    root = Path(baseline_embedding_dir)
    metadata_files = _metadata_files(root)
    metadata_hits: list[dict[str, Any]] = []
    checkpoint_paths: list[str] = []
    train_scripts: list[str] = []
    extract_scripts: list[str] = []
    warnings: list[str] = []

    for metadata_file in metadata_files:
        try:
            text = metadata_file.read_text(encoding="utf-8")
        except Exception:
            text = metadata_file.read_text(encoding="utf-8", errors="ignore")
        flat: dict[str, Any] = {}
        if metadata_file.suffix.lower() == ".json":
            try:
                _flatten_json("", read_json(metadata_file), flat)
            except Exception as exc:
                warnings.append(f"failed to parse json metadata {metadata_file}: {exc}")

        lowered = text.lower()
        matched_keywords = [keyword for keyword in KEYWORDS if keyword.lower() in lowered]
        extracted_paths = _extract_candidate_paths(text)
        explicit_checkpoint_like: list[str] = []
        explicit_script_like: list[str] = []
        for key, value in flat.items():
            if not isinstance(value, str):
                continue
            key_lower = key.lower()
            if any(token in key_lower for token in ("checkpoint", "model_weights", "source_checkpoint", "model_path")):
                explicit_checkpoint_like.append(value)
            if value.endswith(".py") and "train" in value.lower():
                explicit_script_like.append(value)
            if value.endswith(".py") and any(token in value.lower() for token in ("export", "extract")):
                extract_scripts.append(canonical_path_text(resolve_repo_relative_hint(value)))

        checkpoint_paths.extend(_canonicalize_paths([value for value in explicit_checkpoint_like if value.endswith((".pth", ".pt"))]))
        train_scripts.extend(_canonicalize_paths([value for value in explicit_script_like if value.endswith(".py")]))

        metadata_hits.append(
            {
                "file": str(metadata_file),
                "matched_keywords": matched_keywords,
                "extracted_paths": _canonicalize_paths(extracted_paths),
                "flat_key_examples": dict(list(flat.items())[:12]),
            }
        )

    meta_json = root / "meta.json"
    if meta_json.exists():
        try:
            payload = read_json(meta_json)
            model_weights = payload.get("model_weights")
            if isinstance(model_weights, str):
                checkpoint_paths.extend(_canonicalize_paths([model_weights]))
                source_root = resolve_repo_relative_hint(model_weights).parents[2]
                inferred_train = source_root / "train" / "train_protocol_hardmine.py"
                inferred_extract = source_root / "pipeline" / "export_candidate_embeddings.py"
                if inferred_train.exists():
                    train_scripts.append(canonical_path_text(inferred_train))
                if inferred_extract.exists():
                    extract_scripts.append(canonical_path_text(inferred_extract))
        except Exception as exc:
            warnings.append(f"failed to parse {meta_json}: {exc}")

    v2_extract = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "embedding" / "export_embeddings.py"
    if v2_extract.exists():
        extract_scripts.append(canonical_path_text(v2_extract))

    train_split = load_embedding_npz(root / "train_embeddings.npz", "train")
    test_split = load_embedding_npz(root / "test_embeddings.npz", "test")

    checkpoint_paths = sorted(set(checkpoint_paths))
    train_scripts = sorted(set(train_scripts))
    extract_scripts = sorted(set(extract_scripts))
    if not metadata_files:
        warnings.append("no metadata sidecar files found in baseline embedding directory")
    if not checkpoint_paths:
        warnings.append("no checkpoint path recovered from metadata files")

    return {
        "baseline_embedding_dir": str(root),
        "metadata_files_found": [str(path) for path in metadata_files],
        "metadata_text_hits": metadata_hits,
        "possible_checkpoint_paths_from_metadata": checkpoint_paths,
        "possible_train_scripts_from_metadata": train_scripts,
        "possible_extract_scripts_from_metadata": extract_scripts,
        "npz_audit_train": build_npz_audit(train_split),
        "npz_audit_test": build_npz_audit(test_split),
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit baseline embedding metadata for StageB-LoaderAlign.")
    parser.add_argument(
        "--baseline-embedding-dir",
        type=Path,
        default=Path(
            "/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/"
            "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
        ),
    )
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "embedding_metadata_audit.json")
    args = parser.parse_args()
    payload = run_embedding_metadata_audit(args.baseline_embedding_dir)
    write_json(args.output, payload)
    print(json.dumps({"output": str(args.output), "metadata_files_found": payload["metadata_files_found"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

