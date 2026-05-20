from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


EXPERIMENT_ROOT = Path(__file__).resolve().parent
BIO_ROOT = EXPERIMENT_ROOT.parents[1]
RESULTS_DIR = EXPERIMENT_ROOT / "results"
SCAN_JSON = RESULTS_DIR / "historical_recipe_scan.json"

SEARCH_ROOTS = [
    BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve",
    BIO_ROOT / "chaotic_system_cui_3_v4_from_original",
    BIO_ROOT / "KC-NCT-v5.3-improve",
    BIO_ROOT / "WhyImprove",
]

KEYWORDS = [
    "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7",
    "E1",
    "E2",
    "E3",
    "softsame",
    "soft_same",
    "proto",
    "prototype",
    "anchor",
    "hardmine",
    "hard_mine",
    "protocol-hardmine",
    "protocol_hardmine",
    "gamma",
    "g22to28",
    "lr1e7",
    "history.json",
    "config.json",
    "summary.csv",
    "stage1_best.pth",
    "best.pth",
    "test_embeddings.npz",
]

E1_NAME = "v1_softsame_E1_l090_proto025_anchor015_g14to20_lr2e7"
E2_NAME = "v1_softsame_E2_l080_proto030_anchor010_g18to24_lr15e8"
E3_NAME = "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside ContinuationAttribution: {resolved}")


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: Path) -> None:
    assert_inside_experiment(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_safe(obj), handle, ensure_ascii=False, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {"value": payload}
    except Exception as exc:
        return {"_load_error": f"{type(exc).__name__}: {exc}"}


def iter_files() -> list[Path]:
    files: list[Path] = []
    for root in SEARCH_ROOTS:
        if root.exists():
            files.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(files)


def find_by_name(files: list[Path], needle: str, suffix: str | None = None) -> list[Path]:
    out = [path for path in files if needle in str(path)]
    if suffix is not None:
        out = [path for path in out if path.name.endswith(suffix)]
    return sorted(out)


def first_path(paths: list[Path]) -> str | None:
    return str(paths[0]) if paths else None


def prefer_v2(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    for path in paths:
        if "chaotic_system_cui_3_v2_KC-NCT-improve" in str(path):
            return path
    return paths[0]


def find_by_basename(files: list[Path], basename: str) -> Path | None:
    for path in files:
        if path.name == basename:
            return path
    return None


def find_same_named_allowed(files: list[Path], configured_path: str | None) -> str | None:
    if not configured_path:
        return None
    path = Path(str(configured_path))
    if path.is_absolute() and path.exists() and any(root.resolve() in path.resolve().parents for root in SEARCH_ROOTS if root.exists()):
        return str(path)
    match = find_by_basename(files, path.name)
    return str(match) if match is not None else None


def metric_excerpt(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    payload = load_json(path)
    raw_hamming = payload.get("raw_hamming", {}) if isinstance(payload.get("raw_hamming"), dict) else {}
    same_key = payload.get("same_key", {}) if isinstance(payload.get("same_key"), dict) else {}
    return {
        "path": str(path),
        "raw_eer": payload.get("raw_eer"),
        "raw_hamming_eer": payload.get("raw_hamming_eer"),
        "raw_hamming_positive_mean": raw_hamming.get("positive", {}).get("mean") if isinstance(raw_hamming.get("positive"), dict) else None,
        "raw_hamming_impostor_mean": raw_hamming.get("impostor", {}).get("mean") if isinstance(raw_hamming.get("impostor"), dict) else None,
        "normalized_eer": same_key.get("eer"),
    }


def keyword_hit_summary(files: list[Path], limit_per_keyword: int = 20) -> dict[str, Any]:
    text_suffixes = {".py", ".json", ".csv", ".md", ".txt", ".yaml", ".yml"}
    hits: dict[str, Any] = {}
    for keyword in KEYWORDS:
        found: list[str] = []
        low = keyword.lower()
        for path in files:
            path_text = str(path)
            if low in path_text.lower():
                found.append(path_text)
                if len(found) >= limit_per_keyword:
                    break
        if len(found) < limit_per_keyword:
            for path in files:
                if path.suffix.lower() not in text_suffixes:
                    continue
                if str(path) in found:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if low in text.lower():
                    found.append(str(path))
                    if len(found) >= limit_per_keyword:
                        break
        hits[keyword] = found
    return hits


def scan_historical_recipe(write: bool = True) -> dict[str, Any]:
    files = iter_files()

    e1_checkpoint = prefer_v2(find_by_name(files, E1_NAME, "_best.pth"))
    e2_checkpoint = prefer_v2(find_by_name(files, E2_NAME, "_best.pth"))
    e3_checkpoint = prefer_v2(find_by_name(files, E3_NAME, "_best.pth"))
    e1_history = prefer_v2(find_by_name(files, E1_NAME, "_history.json"))
    e2_history = prefer_v2(find_by_name(files, E2_NAME, "_history.json"))
    e3_history = prefer_v2(find_by_name(files, E3_NAME, "_history.json"))
    e2_embedding = prefer_v2(find_by_name(files, E2_NAME + "/test_embeddings.npz"))
    e3_embedding = prefer_v2(find_by_name(files, E3_NAME + "/test_embeddings.npz"))
    e2_raw_report = prefer_v2(find_by_name(files, E2_NAME + "/raw_embedding_report.json"))
    e3_raw_report = prefer_v2(find_by_name(files, E3_NAME + "/raw_embedding_report.json"))
    e3_report = prefer_v2(find_by_name(files, E3_NAME + "_G768_p2_10seed.json"))

    e3_payload = load_json(e3_history) if e3_history is not None else {}
    e3_config = e3_payload.get("config", {}) if isinstance(e3_payload.get("config"), dict) else {}
    e2_payload = load_json(e2_history) if e2_history is not None else {}
    e2_config = e2_payload.get("config", {}) if isinstance(e2_payload.get("config"), dict) else {}

    historical_e3_start = find_same_named_allowed(files, e3_config.get("source_checkpoint"))
    mined_pairs_path = find_same_named_allowed(files, e3_config.get("mined_pairs"))
    mined_summary_path = None
    if mined_pairs_path:
        candidate = Path(mined_pairs_path).with_suffix(Path(mined_pairs_path).suffix + ".summary.json")
        if candidate.exists():
            mined_summary_path = candidate
        else:
            alt = Path(str(mined_pairs_path) + ".summary.json")
            mined_summary_path = alt if alt.exists() else None
    mined_summary = load_json(mined_summary_path) if mined_summary_path is not None else {}

    report = {
        "mode": "continuation_attribution_historical_recipe_scan",
        "searched_roots": [str(root) for root in SEARCH_ROOTS],
        "keywords": KEYWORDS,
        "keyword_hits": keyword_hit_summary(files),
        "target_names": {"E1": E1_NAME, "E2": E2_NAME, "E3": E3_NAME},
        "historical_E1_checkpoint": str(e1_checkpoint) if e1_checkpoint else None,
        "historical_E1_checkpoint_found": e1_checkpoint is not None,
        "historical_E2_checkpoint": str(e2_checkpoint) if e2_checkpoint else None,
        "historical_E2_checkpoint_found": e2_checkpoint is not None,
        "historical_E3_checkpoint": str(e3_checkpoint) if e3_checkpoint else None,
        "historical_E3_checkpoint_found": e3_checkpoint is not None,
        "historical_E1_history": str(e1_history) if e1_history else None,
        "historical_E2_history": str(e2_history) if e2_history else None,
        "historical_E3_history": str(e3_history) if e3_history else None,
        "historical_E2_embedding": str(e2_embedding) if e2_embedding else None,
        "historical_E3_embedding": str(e3_embedding) if e3_embedding else None,
        "historical_E3_final_embedding_path": str(e3_embedding) if e3_embedding else None,
        "historical_E3_start_checkpoint_from_history": e3_config.get("source_checkpoint"),
        "historical_E3_start_checkpoint_resolved_allowed": historical_e3_start,
        "historical_E3_config": e3_config,
        "historical_E2_config": e2_config,
        "softsame_proto_anchor_hardmine_weights": {
            "lambda_softsame": e3_config.get("lambda_soft_same"),
            "lambda_proto": e3_config.get("lambda_soft_proto_same"),
            "lambda_anchor": e3_config.get("lambda_anchor"),
            "lambda_protocol_hardmine": e3_config.get("lambda_protocol_hard"),
            "lambda_protocol_pair_anchor": e3_config.get("lambda_protocol_pair_anchor"),
        },
        "gamma_start": e3_config.get("soft_same_gamma_start"),
        "gamma_end": e3_config.get("soft_same_gamma_end"),
        "lr": e3_config.get("learning_rate"),
        "epochs": e3_config.get("epochs"),
        "batch_size": e3_config.get("batch_size"),
        "protocol_batch_size": e3_config.get("protocol_batch_size"),
        "max_train_samples": None,
        "max_batches": e3_config.get("max_batches"),
        "max_mined_pairs": e3_config.get("max_mined_pairs"),
        "uses_protocol_hardmine": bool(
            float(e3_config.get("lambda_protocol_hard", 0.0) or 0.0) > 0.0
            or float(e3_config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0
        ),
        "uses_ctm_or_protocol_aware_loss": bool(
            float(e3_config.get("lambda_protocol_hard", 0.0) or 0.0) > 0.0
            or float(e3_config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0
        ),
        "mined_pairs_from_history": e3_config.get("mined_pairs"),
        "mined_pairs_resolved_allowed": mined_pairs_path,
        "mined_pairs_summary_path": str(mined_summary_path) if mined_summary_path else None,
        "hardmine_pair_selection_logic": {
            "source": str(mined_summary_path) if mined_summary_path else None,
            "num_pairs": mined_summary.get("num_pairs"),
            "num_ctm_seeds": mined_summary.get("num_ctm_seeds"),
            "top_per_target": mined_summary.get("top_per_target"),
            "select_bits": mined_summary.get("select_bits"),
            "confidence_power": mined_summary.get("confidence_power"),
            "seed_prefix": mined_summary.get("seed_prefix"),
            "reference_distance": mined_summary.get("reference_distance"),
            "summary": "Protocol hard pairs are top-ranked stolen/impostor pairs per target over CTM-selected G768 bits with confidence_power=2.0.",
        },
        "historical_E2_metrics": metric_excerpt(e2_raw_report),
        "historical_E3_metrics": metric_excerpt(e3_raw_report),
        "historical_E3_final_metrics_report": str(e3_report) if e3_report else None,
        "historical_E3_best_loss": e3_payload.get("best_loss"),
        "historical_E3_history_epochs": len(e3_payload.get("history", [])) if isinstance(e3_payload.get("history"), list) else 0,
        "historical_E3_last_history_row": e3_payload.get("history", [])[-1] if isinstance(e3_payload.get("history"), list) and e3_payload.get("history") else None,
        "all_target_files": {
            "E1": [str(path) for path in find_by_name(files, E1_NAME)],
            "E2": [str(path) for path in find_by_name(files, E2_NAME)],
            "E3": [str(path) for path in find_by_name(files, E3_NAME)],
        },
    }

    if write:
        save_json(report, SCAN_JSON)
    return report


def main() -> None:
    report = scan_historical_recipe(write=True)
    print(f"historical_recipe_scan: {SCAN_JSON}")
    print(f"historical_E2_checkpoint: {report.get('historical_E2_checkpoint')}")
    print(f"historical_E3_checkpoint: {report.get('historical_E3_checkpoint')}")
    print(f"historical_E3_start_checkpoint_resolved_allowed: {report.get('historical_E3_start_checkpoint_resolved_allowed')}")
    print(f"mined_pairs_resolved_allowed: {report.get('mined_pairs_resolved_allowed')}")


if __name__ == "__main__":
    main()
