from __future__ import annotations

from pathlib import Path
from typing import Any

from safety_utils import RESULTS_DIR, load_stage_config, write_json
from training_resource_finder import find_training_resources


def run_training_resource_audit(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_stage_config()
    audit = find_training_resources(list(cfg["training_resource_search_roots"]))
    write_json(Path(RESULTS_DIR) / "training_resource_audit.json", audit)
    return audit


def main() -> None:
    run_training_resource_audit()


if __name__ == "__main__":
    main()
