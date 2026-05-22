**Caption.** Table 2. Diagnostic security and leakage checks under the current protocol. Unknown-key success depends on strict key/tag rejection; leakage improvement is not zero leakage, and fresh validation remains required.

# Security Summary

| metric | H1 baseline | KOST v1 H2 | KOST-KG Phase2B | Final candidate | pass |
| --- | --- | --- | --- | --- | --- |
| unknown-key | 0.000008 | 0.438095 | pass=True, FAR=0.000000 | pass=True, FAR=0.000000 | True |
| stolen-key EER | 0.072424 reference baseline | 0.064204 | 0.064204 | 0.064204 | True |
| revocation | 0.409233 | 0.584914 | 0.584914 | 0.584914 | True |
| no-key NN top1 | not comparable | 1.000000 | 0.033333 | 0.033333 | True |
| allpairs | 0.091703 | 0.090158 | 0.090158 | 0.090158 | True |
| leakage flag | baseline protected-template guardrail | severe_leakage_warning | no_key_leakage_improved_with_key_invertibility_risk | no-key leakage improved; with-key invertibility caveat remains | True |
