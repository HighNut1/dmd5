"""Real model wrapper contract for v2.

Forward output keys: feature, z_prebinary, soft_binary, hard_binary, reliability, identity_logits.
"""
REQUIRED_FORWARD_KEYS = ("feature", "z_prebinary", "soft_binary", "hard_binary", "reliability", "identity_logits")
