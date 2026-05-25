# Success Criteria

These criteria are frozen before any future fresh validation.

## Primary Success

| Criterion | Frozen value |
| --- | --- |
| fresh_reference_EER_lt | 0.07 |
| fresh_allpairs_condition | fresh_allpairs <= 0.09278 or not worse than H1 fresh baseline by more than predeclared tolerance |
| unknown_key_pass | True |
| stolen_key_sub7 | True |
| revocation_pass | True |
| leakage_improved | True |
| threshold_balanced_lte | 0.08 |
| final_test_used_for_selection | False |

## Secondary Success

| Criterion | Frozen value |
| --- | --- |
| fresh_reference_EER_lt_H1_fresh_EER | True |
| security_guardrails_pass | True |
| threshold_does_not_catastrophically_fail | True |
| allpairs_not_worse_than_H1_by_large_margin | True |

## Failure Criteria

- fresh EER not better than H1
- unknown/revocation/leakage key guardrail fails
- threshold transfer collapses
- success requires post-hoc threshold/candidate adjustment
- fresh final used to tune anything

## Claim Limits

- No deploy claim from current protocol alone.
- Formal deploy claim requires fresh validation.
