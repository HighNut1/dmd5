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
SCAN_JSON = RESULTS_DIR / "e1e2_recipe_scan.json"

SEARCH_ROOTS = [
    BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve",
    BIO_ROOT / "WhyImprove" / "ContinuationAttribution",
]

E1_NAME = "v1_softsame_E1_l090_proto025_anchor015_g14to20_lr2e7"
E2_NAME = "v1_softsame_E2_l080_proto030_anchor010_g18to24_lr15e8"
E3_NAME = "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
MINED_NAME = "protocol_hard_pairs_G768_p2_s8_top24.npz"

KEYWORDS = [
    E1_NAME,
    E2_NAME,
    "best.pth",
    "last.pth",
    "history.json",
    "history.csv",
    "test_embeddings.npz",
    "train_embeddings.npz",
    "raw_embedding_report.json",
    MINED_NAME,
    "soft_same",
    "softsame",
    "proto",
    "anchor",
    "protocol_hard",
    "protocol_pair_anchor",
    "gamma",
    "source_checkpoint",
]


def assert_inside_experiment(path: Path) -> None:
    resolved = Path(path).resolve()
    root = EXPERIMENT_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside E1E2Attribution: {resolved}")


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


def load_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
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


def resolve_allowed_path(files: list[Path], configured_path: str | None) -> str | None:
    if not configured_path:
        return None
    path = Path(str(configured_path))
    if path.is_absolute() and path.exists():
        resolved = path.resolve()
        for root in SEARCH_ROOTS:
            if root.exists() and (resolved == root.resolve() or root.resolve() in resolved.parents):
                return str(path)
    match = find_by_basename(files, path.name)
    return str(match) if match is not None else None


def metric_excerpt(path: Path | None) -> dict[str, Any]:
    payload = load_json(path)
    raw_hamming = payload.get("raw_hamming", {}) if isinstance(payload.get("raw_hamming"), dict) else {}
    same_key = payload.get("same_key", {}) if isinstance(payload.get("same_key"), dict) else {}
    return {
        "path": str(path) if path else None,
        "raw_eer": payload.get("raw_eer"),
        "raw_hamming_eer": payload.get("raw_hamming_eer"),
        "raw_hamming_positive_mean": raw_hamming.get("positive", {}).get("mean") if isinstance(raw_hamming.get("positive"), dict) else None,
        "raw_hamming_impostor_mean": raw_hamming.get("impostor", {}).get("mean") if isinstance(raw_hamming.get("impostor"), dict) else None,
        "normalized_eer": same_key.get("eer"),
    }


def keyword_hits(files: list[Path], limit: int = 25) -> dict[str, list[str]]:
    suffixes = {".py", ".json", ".csv", ".md", ".txt", ".yaml", ".yml"}
    out: dict[str, list[str]] = {}
    for keyword in KEYWORDS:
        hits: list[str] = []
        low = keyword.lower()
        for path in files:
            if low in str(path).lower():
                hits.append(str(path))
                if len(hits) >= limit:
                    break
        if len(hits) < limit:
            for path in files:
                if path.suffix.lower() not in suffixes or str(path) in hits:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if low in text.lower():
                    hits.append(str(path))
                    if len(hits) >= limit:
                        break
        out[keyword] = hits
    return out


def extract_recipe(name: str, files: list[Path]) -> dict[str, Any]:
    checkpoint = prefer_v2(find_by_name(files, name, "_best.pth"))
    last_checkpoint = prefer_v2(find_by_name(files, name, "_last.pth"))
    history_json = prefer_v2(find_by_name(files, name, "_history.json"))
    history_csv = prefer_v2(find_by_name(files, name, "_history.csv"))
    embedding = prefer_v2(find_by_name(files, name + "/test_embeddings.npz"))
    train_embedding = prefer_v2(find_by_name(files, name + "/train_embeddings.npz"))
    raw_report = prefer_v2(find_by_name(files, name + "/raw_embedding_report.json"))
    report_10seed = prefer_v2(find_by_name(files, name + "_G768_p2_10seed.json"))

    payload = load_json(history_json)
    config = payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    source_checkpoint = resolve_allowed_path(files, config.get("source_checkpoint"))
    mined_pairs = resolve_allowed_path(files, config.get("mined_pairs"))

    return {
        "name": name,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_found": checkpoint is not None,
        "last_checkpoint": str(last_checkpoint) if last_checkpoint else None,
        "embedding": str(embedding) if embedding else None,
        "train_embedding": str(train_embedding) if train_embedding else None,
        "history": str(history_json) if history_json else None,
        "history_csv": str(history_csv) if history_csv else None,
        "config": config,
        "source_checkpoint_from_history": config.get("source_checkpoint"),
        "source_checkpoint_resolved_allowed": source_checkpoint,
        "uses_protocol_hardmine": bool(
            float(config.get("lambda_protocol_hard", 0.0) or 0.0) > 0.0
            or float(config.get("lambda_protocol_pair_anchor", 0.0) or 0.0) > 0.0
        ),
        "mined_pairs_from_history": config.get("mined_pairs"),
        "mined_pairs_resolved_allowed": mined_pairs,
        "lambda_soft_same": config.get("lambda_soft_same"),
        "lambda_soft_proto_same": config.get("lambda_soft_proto_same"),
        "lambda_anchor": config.get("lambda_anchor"),
        "lambda_protocol_hard": config.get("lambda_protocol_hard"),
        "lambda_protocol_pair_anchor": config.get("lambda_protocol_pair_anchor"),
        "gamma_start": config.get("soft_same_gamma_start"),
        "gamma_end": config.get("soft_same_gamma_end"),
        "lr": config.get("learning_rate"),
        "epochs": config.get("epochs"),
        "batch_size": config.get("batch_size"),
        "protocol_batch_size": config.get("protocol_batch_size"),
        "best_loss": payload.get("best_loss"),
        "final_loss": payload.get("history", [])[-1].get("loss") if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "last_history_row": payload.get("history", [])[-1] if isinstance(payload.get("history"), list) and payload.get("history") else None,
        "raw_embedding_report": str(raw_report) if raw_report else None,
        "historical_raw_embedding_metrics": metric_excerpt(raw_report),
        "historical_ctm_report_10seed": str(report_10seed) if report_10seed else None,
    }


def scan_e1e2_recipe(write: bool = True) -> dict[str, Any]:
    files = iter_files()
    e1 = extract_recipe(E1_NAME, files)
    e2 = extract_recipe(E2_NAME, files)
    e3_embedding = prefer_v2(find_by_name(files, E3_NAME + "/test_embeddings.npz"))
    e3_checkpoint = prefer_v2(find_by_name(files, E3_NAME, "_best.pth"))
    mined_pairs = prefer_v2(find_by_name(files, MINED_NAME))
    mined_summary = None
    if mined_pairs is not None:
        summary_candidates = [
            Path(str(mined_pairs) + ".summary.json"),
            mined_pairs.with_suffix(mined_pairs.suffix + ".summary.json"),
        ]
        mined_summary = next((path for path in summary_candidates if path.exists()), None)

    report = {
        "mode": "e1e2_attribution_recipe_scan",
        "searched_roots": [str(root) for root in SEARCH_ROOTS],
        "target_names": {"E1": E1_NAME, "E2": E2_NAME, "E3": E3_NAME},
        "keyword_hits": keyword_hits(files),
        "historical_E1_checkpoint": e1["checkpoint"],
        "historical_E1_checkpoint_found": e1["checkpoint_found"],
        "historical_E1_embedding": e1["embedding"],
        "historical_E1_history": e1["history"],
        "historical_E1_config": e1["config"],
        "historical_E2_checkpoint": e2["checkpoint"],
        "historical_E2_checkpoint_found": e2["checkpoint_found"],
        "historical_E2_embedding": e2["embedding"],
        "historical_E2_history": e2["history"],
        "historical_E2_config": e2["config"],
        "historical_E3_checkpoint": str(e3_checkpoint) if e3_checkpoint else None,
        "historical_E3_embedding": str(e3_embedding) if e3_embedding else None,
        "E1": e1,
        "E2": e2,
        "E1_source_checkpoint": e1["source_checkpoint_from_history"],
        "E1_source_checkpoint_resolved_allowed": e1["source_checkpoint_resolved_allowed"],
        "E2_source_checkpoint": e2["source_checkpoint_from_history"],
        "E2_source_checkpoint_resolved_allowed": e2["source_checkpoint_resolved_allowed"],
        "E1_uses_protocol_hardmine": e1["uses_protocol_hardmine"],
        "E2_uses_protocol_hardmine": e2["uses_protocol_hardmine"],
        "E1_mined_pairs": e1["mined_pairs_resolved_allowed"],
        "E2_mined_pairs": e2["mined_pairs_resolved_allowed"],
        "protocol_hard_pairs": str(mined_pairs) if mined_pairs else None,
        "protocol_hard_pairs_summary": str(mined_summary) if mined_summary else None,
        "protocol_hard_pairs_summary_payload": load_json(mined_summary),
        "scan_failure": not (e1["checkpoint_found"] and e2["checkpoint_found"]),
        "scan_diagnostics": [] if (e1["checkpoint_found"] and e2["checkpoint_found"]) else [
            "historical E1 or E2 checkpoint was not found; training matrix should not run.",
        ],
    }
    if write:
        save_json(report, SCAN_JSON)
    return report


def main() -> None:
    report = scan_e1e2_recipe(write=True)
    print(f"e1e2_recipe_scan: {SCAN_JSON}")
    print(f"historical_E1_checkpoint: {report.get('historical_E1_checkpoint')}")
    print(f"historical_E2_checkpoint: {report.get('historical_E2_checkpoint')}")
    print(f"E1 source checkpoint: {report.get('E1_source_checkpoint')}")
    print(f"E2 source checkpoint: {report.get('E2_source_checkpoint')}")


if __name__ == "__main__":
    main()
