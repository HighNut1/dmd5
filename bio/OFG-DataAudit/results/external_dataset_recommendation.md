# External Dataset Recommendation

No external dataset was downloaded by this audit.

## Recommended Roles

- FVC2000/FVC2002/FVC2006: best first additions for same-domain fingerprint pretraining and cross-database generalization checks.
- NIST SD300/SD302: useful for larger-scale fingerprint pretraining and orientation/quality learning when available under the right license/access rules.
- LivDet: useful for texture, quality, spoof/noise robustness pretraining. It should not be treated as the primary identity-verification training set.

## Recommendation

Use external-data pretraining before making large OFG-v2 or SSL claims. Keep the current FVC2004/Final-D4 test protocol as the final held-out evaluation. External data can initialize the backbone, tune prior heads, or stress-test generalization, but it must not change the identity split, selected-bit protocol, thresholding convention, or final test set used for Final-D4 comparisons.

## Fairness Rules

- Report whether external data was used for pretraining, training, validation, or only diagnostics.
- Do not mix external identities into the current Final-D4 held-out test.
- Freeze the Final-D4 protocol before model selection.
- Run checkpoint-specific unknown/revocation evaluation for any improving checkpoint.
- Keep an internal no-external-data baseline for attribution.
