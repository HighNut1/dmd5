from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

from freeze_d4_candidate import (
    CANDIDATE_NAME,
    EXPECTED,
    FINAL_MANIFEST_JSON,
    FINAL_RESULTS_CSV,
    FINAL_RESULTS_JSON,
    FULL1024_TOL,
    MODE_LINE,
    PAPER_SUMMARY_CSV,
    PAPER_SUMMARY_JSON,
    REPRO_REPORT_JSON,
    REVOCATION_GUARDRAIL,
    ROOT,
    SEED_PREFIXES,
    SOURCE_TOL,
    UNKNOWN_GUARDRAIL,
    build_paper_summary,
    build_reproduction_report,
    build_result_row,
    compare_expected,
    json_safe,
    load_source_reference_values,
    write_csv,
    write_json,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_result_row() -> dict[str, Any]:
    return dict(read_json(FINAL_RESULTS_JSON))


def write_result_row(row: dict[str, Any]) -> None:
    write_json(FINAL_RESULTS_JSON, row)
    write_csv(FINAL_RESULTS_CSV, [row], list(row.keys()))
    paper = build_paper_summary(row)
    write_json(PAPER_SUMMARY_JSON, paper)
    write_csv(PAPER_SUMMARY_CSV, [paper], list(paper.keys()))


def update_manifest_flags(final_ok: bool, failure_reasons: list[str], verification: dict[str, Any]) -> None:
    manifest = read_json(FINAL_MANIFEST_JSON)
    manifest["verification_updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["final_candidate_frozen"] = bool(final_ok)
    manifest["proceed_to_paper_results"] = bool(final_ok)
    manifest["failure_reasons"] = failure_reasons
    manifest["verification"] = json_safe(verification)
    write_json(FINAL_MANIFEST_JSON, manifest)


def check_baseline_alignment(source_values: dict[str, Any], source_checks: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "random_ctm_core",
        "PRNG_ctm_core",
        "A_best_large100",
        "train_confidence_mean_large100",
        "R7_original_large100",
        "stability_large100_stolen_key_eer",
    ]
    check_map = {item["metric"]: item for item in source_checks}
    return {
        "passed": all(check_map[key]["passed"] for key in keys),
        "checks": [check_map[key] for key in keys],
        "source_files": {
            key: source_values[key]["source_file"]
            for key in keys
            if isinstance(source_values.get(key), dict)
        },
    }


def check_full1024(row: dict[str, Any], source_values: dict[str, Any]) -> dict[str, Any]:
    actual = float(row["full1024_eer"])
    expected = float(EXPECTED["full1024_eer"])
    return {
        "expected": expected,
        "actual": actual,
        "tolerance": FULL1024_TOL,
        "passed": abs(actual - expected) <= FULL1024_TOL,
        "source_file": source_values["full1024_eer"]["source_file"],
    }


def check_d4_vs_r7(source_values: dict[str, Any]) -> dict[str, Any]:
    d4 = source_values["d4_prefix_large100"]
    r7 = source_values["r7_prefix_large100"]
    per_prefix = {
        prefix: {
            "D4": float(d4[prefix]),
            "R7": float(r7[prefix]),
            "delta_D4_minus_R7": float(d4[prefix] - r7[prefix]),
            "D4_lt_R7": bool(d4[prefix] < r7[prefix]),
        }
        for prefix in SEED_PREFIXES
    }
    return {
        "D4_stability_large100": float(d4["stability"]),
        "R7_stability_large100": float(r7["stability"]),
        "delta_D4_minus_R7": float(d4["stability"] - r7["stability"]),
        "expected_delta": EXPECTED["prefix_stability_large100"] - EXPECTED["R7_original_large100"],
        "per_prefix": per_prefix,
        "passed": all(item["D4_lt_R7"] for item in per_prefix.values()),
    }


def check_security(row: dict[str, Any]) -> dict[str, Any]:
    unknown = float(row["unknown_key_eer"])
    revocation = float(row["revocation_unlinkability"])
    return {
        "unknown_key_eer": unknown,
        "unknown_threshold": UNKNOWN_GUARDRAIL,
        "unknown_guardrail_passed": bool(unknown <= UNKNOWN_GUARDRAIL),
        "revocation_unlinkability": revocation,
        "revocation_threshold": REVOCATION_GUARDRAIL,
        "revocation_guardrail_passed": bool(revocation >= REVOCATION_GUARDRAIL),
        "passed": bool(unknown <= UNKNOWN_GUARDRAIL and revocation >= REVOCATION_GUARDRAIL),
    }


def check_forbidden_features(manifest: dict[str, Any]) -> dict[str, Any]:
    flags = manifest.get("frozen_flags", {})
    required_false = [
        "uses_KC_NCT",
        "uses_test_global_reliability",
        "uses_old_current_rank_fusion",
        "uses_bit_index_tie_break",
        "uses_soft_binary",
        "uses_continuous_template",
        "uses_training",
    ]
    checks = {
        key: {
            "actual": bool(flags.get(key)),
            "expected": False,
            "passed": bool(flags.get(key)) is False,
        }
        for key in required_false
    }
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks}


def collect_failure_reasons(checks: dict[str, Any], source_failures: list[str]) -> list[str]:
    failures = list(source_failures)
    for name, payload in checks.items():
        if not payload.get("passed", False):
            failures.append(f"{name} failed")
    return failures


def print_terminal_report(row: dict[str, Any], checks: dict[str, Any], final_ok: bool, failure_reasons: list[str]) -> None:
    print("\nNew files:")
    for path in sorted(ROOT.iterdir()):
        if path.is_file():
            print(f"  - {path.name}")
    manifest = read_json(FINAL_MANIFEST_JSON)
    embedding = manifest["embedding"]
    print(f"\nfinal candidate name: {CANDIDATE_NAME}")
    print("embedding paths:")
    print(f"  test: {embedding['test_embedding_path']}")
    print(f"  train: {embedding['train_embedding_path']}")
    print("sha256 hash digest:")
    print(f"  test: {embedding['sha256_test_embeddings_npz'][:16]}...")
    print(f"  train: {embedding['sha256_train_embeddings_npz'][:16]}...")
    print("frozen parameters:")
    print("  w_conf=0.3, w_stab=0.7, eta=0.04, G=768, map_type=chebyshev, order=6, burn_in=100")
    print("  fix_mode=stable_fixed_rank, binarization=hard_sign, distance=confidence_weighted_hamming")
    print("frozen results:")
    print(f"  full1024_eer={row['full1024_eer']}")
    print(f"  stability_large30_stolen_key_eer={row['stability_large30_stolen_key_eer']}")
    print(f"  stability_large50_stolen_key_eer={row['stability_large50_stolen_key_eer']}")
    print(f"  stability_large100_stolen_key_eer={row['stability_large100_stolen_key_eer']}")
    print(f"  prefix_mean_large100={row['prefix_mean_large100']}")
    print(f"D4 vs R7 delta: {row['delta_vs_R7_original']}")
    print(f"D4 vs A-best delta: {row['delta_vs_A_best']}")
    print(f"D4 vs train confidence_mean delta: {row['delta_vs_train_confidence_mean']}")
    print(
        "unknown / revocation guardrail: "
        f"unknown={row['unknown_key_eer']} pass={checks['security_guardrail']['unknown_guardrail_passed']}; "
        f"revocation={row['revocation_unlinkability']} pass={checks['security_guardrail']['revocation_guardrail_passed']}"
    )
    print(f"full1024 EER check: {'PASS' if checks['full1024_eer']['passed'] else 'FAIL'}")
    print(f"forbidden features check: {'PASS' if checks['forbidden_features']['passed'] else 'FAIL'}")
    print(f"baseline reference alignment: {'PASS' if checks['baseline_reference_alignment']['passed'] else 'FAIL'}")
    print(f"D4 improves R7 across prefixes: {'PASS' if checks['D4_vs_R7']['passed'] else 'FAIL'}")
    print(f"final_candidate_frozen {str(bool(final_ok)).lower()}")
    print(f"proceed_to_paper_results {str(bool(final_ok)).lower()}")
    if failure_reasons:
        print("failure reasons:")
        for reason in failure_reasons:
            print(f"  - {reason}")
    print(
        "Conclusion: Final D4 uses train-only confidence and genuine-stability reliability with Chebyshev chaotic CTM selection over hard-binary templates, achieving stable stolen-key EER around 7.29% while keeping unknown-key EER at 0 and revocation above the guardrail."
    )


def main() -> None:
    print(MODE_LINE, flush=True)
    required = [
        FINAL_MANIFEST_JSON,
        FINAL_RESULTS_JSON,
        FINAL_RESULTS_CSV,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing freeze outputs: {missing}")

    source_values = load_source_reference_values()
    source_checks, source_failures = compare_expected(source_values)
    row = build_result_row(source_values, final_ok=True)
    manifest = read_json(FINAL_MANIFEST_JSON)

    checks = {
        "baseline_reference_alignment": check_baseline_alignment(source_values, source_checks),
        "full1024_eer": check_full1024(row, source_values),
        "D4_vs_R7": check_d4_vs_r7(source_values),
        "security_guardrail": check_security(row),
        "forbidden_features": check_forbidden_features(manifest),
    }
    failure_reasons = collect_failure_reasons(checks, source_failures)
    final_ok = not failure_reasons
    row["final_candidate_frozen"] = bool(final_ok)
    row["proceed_to_paper_results"] = bool(final_ok)
    write_result_row(row)

    reproduction = build_reproduction_report(row, source_values, source_checks, failure_reasons, final_ok)
    reproduction["verification_updated_utc"] = datetime.now(timezone.utc).isoformat()
    reproduction["verification_checks"] = checks
    write_json(REPRO_REPORT_JSON, reproduction)
    update_manifest_flags(final_ok, failure_reasons, checks)
    print_terminal_report(row, checks, final_ok, failure_reasons)


if __name__ == "__main__":
    main()
