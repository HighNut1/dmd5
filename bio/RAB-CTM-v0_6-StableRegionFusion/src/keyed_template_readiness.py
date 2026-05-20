from __future__ import annotations

from pathlib import Path
from typing import Any

from .reporting import BIO_ROOT, ROOT, write_json


def run_keyed_template_readiness() -> dict[str, Any]:
    embedding_path = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "results" / "embeddings" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "test_embeddings.npz"
    mask_path = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "masks" / "B0_FinalD4_single.json"
    sample_level_available = embedding_path.exists()
    readiness = {
        "sample_level_block_codes_available": bool(sample_level_available),
        "block_template_generation_available": bool(sample_level_available),
        "selected_bit_mask_available": bool(mask_path.exists()),
        "versioned_block_template_possible": bool(sample_level_available and mask_path.exists()),
        "unknown_key_eval_possible": False,
        "revocation_eval_possible": False,
        "required_next_implementation": [
            "export sample-level aligned block binary codes, not only pair-level scores",
            "derive per-block selected-bit masks under key/version namespace",
            "evaluate same-key, unknown-key, and cross-version revocation with protected block templates",
            "add alignment metadata such as core-point or soft attention region IDs",
        ],
        "recommend_rab_v1_5_aligned_blocks": bool(sample_level_available),
        "note": "Contiguous 16x64 codes can be reconstructed from embeddings, but v0.6 pair-level scores alone are insufficient for unknown/revocation evaluation.",
    }
    write_json(ROOT / "results" / "keyed_template_readiness.json", readiness)
    return readiness

