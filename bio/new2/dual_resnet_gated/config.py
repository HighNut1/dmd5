from __future__ import annotations

from pathlib import Path


EXPERIMENT_NAME = "dual_resnet_gated"
EXPERIMENT_DIR = Path(__file__).resolve().parent

BACKBONE_A = "resnet34"
BACKBONE_B = "resnet18"

HASH_BIT = 1024
PRETRAINED = True
SEED = 42

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

BETA_START = 1.0
BETA_END = 50.0

ALPHA_QUANT = 0.01
ALPHA_BALANCE = 0.01
ALPHA_DIVERSITY = 0.02
ALPHA_GATE_BALANCE = 0.01

GATE_HIDDEN_DIM = 512

CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
RESULT_DIR = EXPERIMENT_DIR / "results"

