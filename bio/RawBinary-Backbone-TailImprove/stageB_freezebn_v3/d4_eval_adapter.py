from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/d4_eval_adapter.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_stageb_d4_adapter", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B d4 adapter from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

PreparedD4Source = _MODULE.PreparedD4Source
SelectedIndexPack = _MODULE.SelectedIndexPack
rank_percentile = _MODULE.rank_percentile
normalize_score = _MODULE.normalize_score
compute_reliability_score = _MODULE.compute_reliability_score
prepare_d4_source = _MODULE.prepare_d4_source
build_selected_index_pack = _MODULE.build_selected_index_pack
evaluate_seed_with_pack = _MODULE.evaluate_seed_with_pack
evaluate_large_seed_block = _MODULE.evaluate_large_seed_block
