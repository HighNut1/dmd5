from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_loader_align/d4_selector_utils.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_v2_loader_align_d4_selector_utils", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load loader-align d4 selector utils from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

rank_percentile = _MODULE.rank_percentile
normalize_score = _MODULE.normalize_score
compute_reliability_score = _MODULE.compute_reliability_score
stable_hash_to_float_seed = _MODULE.stable_hash_to_float_seed
chebyshev_sequence = _MODULE.chebyshev_sequence
select_confidence_chaos_bits = _MODULE.select_confidence_chaos_bits
