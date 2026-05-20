from __future__ import annotations
from pathlib import Path
import json

STAGE_ROOT = Path(__file__).resolve().parent
MODE_LINE = "CTM-AWARE-JOINT-BINARY-RETRAIN-V1 MODE: joint retraining of binary representation and CTM selector; layer4/head fine-tuning; alternating CTM mask; security/stability guarded; no old-directory writes."

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
