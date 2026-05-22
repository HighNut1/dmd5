from __future__ import annotations

from . import CANONICAL


def build() -> str:
    return f"""## 4. Method

### 4.1 G2 Score Sufficient Statistics

For each selected prebinary vector `z`, KOST-KG uses the same sufficient statistics as the G2 oracle:

```text
u = tanh(10z)
active = I(|z| >= 0.02)
t = sign(z) * active
a = active
```

The soft component depends on the inner product of `u`; the ternary component depends on the active signed vector `t` normalized by active overlap `a`.

### 4.2 Orthogonal Score-preserving Template

The H2 candidate applies a keyed Hadamard orthogonal transform to the selected vectors and stores q8 transformed components. Orthogonality preserves the correct-key inner products used by the soft and ternary score.

### 4.3 Key-gated Storage

The canonical KOST vector `y` is stored through a salt/key-conditioned alignment:

```text
stored = P_salt,key D_salt,key y
```

The permutation and sign mask are not stored in plaintext. Correct-key access reconstructs canonical alignment; wrong-key or no-key access is either rejected or left unaligned.

### 4.4 Correct-key Matcher

With correct key/tag validation, the matcher unwraps enrollment and probe templates and computes:

```text
soft_dist = (1 - <y_u^e, y_u^p> / G) / 2
ternary_dist = (1 - <y_t^e, y_t^p> / <y_a^e, y_a^p>) / 2
score = 0.05 * soft_dist + 0.95 * ternary_dist
```

Lower scores indicate more genuine pairs.

### 4.5 zNorm Cohort Normalization

The final score variant is enrollment-side z-norm using the frozen calibration+validation cohort. The normalized score is:

```text
score_norm = (score - median_enroll_cohort) / IQR_enroll_cohort
```

No final-reference labels are used to fit the cohort.

### 4.6 T11 Impostor-tail Threshold

T11 sets the z-norm threshold from the development impostor tail at target FAR 0.010. The frozen threshold is:

```text
threshold = {CANONICAL['threshold']:.15f}
```
"""
