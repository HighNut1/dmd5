from __future__ import annotations

from . import METHOD_NAME, NOTICE, PAPER_DIR, REPORTS_DIR, THRESHOLD, write_text


def run() -> dict[str, str]:
    equations = f"""# {METHOD_NAME} Method Equations

{NOTICE}

## G2 Components

Given selected prebinary vector `z` over `G=768` dimensions:

```text
u = tanh(10 z)
active = I(|z| >= 0.02)
t = sign(z) * active
a = active
```

## Keyed Orthogonal Template

For the frozen H2 candidate, a key-conditioned Hadamard orthogonal map is applied:

```text
y_u = R_key u
y_t = R_key t
y_a = R_key a
```

The H2 candidate stores q8 quantized transformed vectors.

## Key-Gated Storage

The stored representation is salt/key aligned:

```text
stored = P_salt,key D_salt,key y
```

The permutation `P` and sign mask `D` are not stored in plaintext. Correct key unwrap recovers the canonical vector; wrong-key/no-key access is rejected or left unaligned.

## Matching Score

```text
soft_dist = (1 - <y_u^e, y_u^p> / G) / 2
ternary_dist = (1 - <y_t^e, y_t^p> / <y_a^e, y_a^p>) / 2
score = 0.05 * soft_dist + 0.95 * ternary_dist
```

Lower scores are more genuine.

## z-Norm and Frozen Threshold

Phase2C/2D use enrollment-side z-norm with the frozen calibration+validation cohort:

```text
score_norm = (score - median_enroll_cohort) / IQR_enroll_cohort
```

The frozen T11 threshold is the calibration+validation impostor-tail FAR=0.010 threshold on z-norm scores:

```text
threshold = {THRESHOLD:.15f}
```
"""
    spec = f"""# Method Spec: {METHOD_NAME}

{equations}

## Security Framing

Unknown-key matching uses strict key checks and key-gated storage alignment. Revocation is achieved by changing key/version, which changes both KOST transform and storage alignment. No raw image, raw prebinary vector, or unprotected canonical KOST vector is stored in the final candidate package.
"""
    write_text(PAPER_DIR / "method_equations.md", equations)
    write_text(REPORTS_DIR / "method_spec_kost_kg_h2_znorm_t11.md", spec)
    return {
        "method_spec": str(REPORTS_DIR / "method_spec_kost_kg_h2_znorm_t11.md"),
        "method_equations": str(PAPER_DIR / "method_equations.md"),
    }
