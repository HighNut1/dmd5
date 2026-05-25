# Domain Generalization Roadmap

## A. Upstream feature robustness

- priority: 1
- expected benefit: address root source-feature/domain shift
- risk: requires new training and new candidate version
- data needed: development data only; new held-out confirm required
- can use DB1 diagnostic information: True
- confirm requirement: reserved fresh dataset not observed during development

## B. Preprocessing harmonization

- priority: 3
- expected benefit: reduce avoidable domain/preprocessing drift
- risk: may not solve source separability
- data needed: preprocessing audits and development data
- can use DB1 diagnostic information: True
- confirm requirement: confirm on reserved dataset

## C. Active-overlap-aware KOST score

- priority: 2
- expected benefit: stabilize active-mask and low-overlap pair behavior
- risk: new score/candidate must be pre-registered
- data needed: diagnostic/development scores only
- can use DB1 diagnostic information: True
- confirm requirement: new held-out confirm after freeze

## D. Threshold calibration robustness

- priority: 2
- expected benefit: reduce T11 over-conservative FRR under domain shift
- risk: threshold work can easily become post-hoc tuning
- data needed: harder dev protocol; no DB1 final tuning for final claim
- can use DB1 diagnostic information: True
- confirm requirement: pre-registered threshold policy and reserved confirm

## E. Multi-dataset protocol

- priority: 1
- expected benefit: separate diagnostic development from confirm evidence
- risk: data availability and protocol complexity
- data needed: observed diagnostic set plus reserved confirm set
- can use DB1 diagnostic information: True
- confirm requirement: reserved fresh dataset before evaluation

## F. Alternative protected matcher / backbone

- priority: 4
- expected benefit: fallback if upstream G2/OFG remains weak
- risk: larger scope and new method identity
- data needed: new backbone training and full audit
- can use DB1 diagnostic information: True
- confirm requirement: new frozen candidate plus new fresh confirm

