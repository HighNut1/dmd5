from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_SOURCE = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB/hard_negative_miner.py")
_SPEC = importlib.util.spec_from_file_location("stageB_refine_stageb_hard_negative_miner", str(_SOURCE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load Stage B hard negative miner from {_SOURCE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

build_hard_negative_pool = _MODULE.build_hard_negative_pool
hard_negative_report_row = _MODULE.hard_negative_report_row
