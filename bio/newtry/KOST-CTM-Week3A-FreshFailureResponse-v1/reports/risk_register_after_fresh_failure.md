# Risk Register After Fresh Failure

## first fresh validation failed

- severity: high
- evidence: FVC2002_DB1_A primary_success=false
- mitigation: lock failure and update claims
- required next step: new confirm required

## fresh EER > 12%

- severity: high
- evidence: final fresh EER=0.1241
- mitigation: domain-generalization roadmap
- required next step: develop and validate new version

## threshold FRR > 50%

- severity: high
- evidence: FRR=0.5143
- mitigation: threshold-transfer research only under new protocol
- required next step: pre-register robust threshold policy

## no trusted H1 fresh baseline

- severity: high
- evidence: H1 old replay failed
- mitigation: repair H1 exporter/baseline
- required next step: Week3B H1 repair

## G2 oracle diagnostic caveat

- severity: medium
- evidence: raw G2 exact replay failed/caveated
- mitigation: do not use as primary success lane
- required next step: keep caveat

## CCF-B acceptance risk increased

- severity: high
- evidence: fresh failure and incomplete baselines
- mitigation: delay or reframe
- required next step: new confirm or failure-aware paper

## method depends on source feature generalization

- severity: high
- evidence: G2/KOST v1 fresh EER=0.1268
- mitigation: upstream robustness work
- required next step: new domain-robust source network

## DB1_A no longer fresh confirm

- severity: high
- evidence: DB1 final observed
- mitigation: reserve new fresh dataset
- required next step: manual gate and preregistration

## accidental post-hoc tuning on DB1_A

- severity: high
- evidence: DB1 diagnostics available
- mitigation: no-tuning guardrail
- required next step: separate development and confirm evidence

