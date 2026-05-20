from __future__ import annotations

def security_pass(unknown_key_eer, revocation, bit_flip, unknown_guardrail=0.001, revocation_guardrail=0.396, bit_flip_guardrail=0.015):
    return unknown_key_eer <= unknown_guardrail and revocation >= revocation_guardrail and bit_flip <= bit_flip_guardrail
