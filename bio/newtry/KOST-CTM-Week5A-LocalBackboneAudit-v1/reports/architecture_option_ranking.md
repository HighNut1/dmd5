# Architecture Option Ranking

| rank | option | reason | expected benefit | risk |
| --- | --- | --- | --- | --- |
| 1 | Backbone-DG-KOST | Week4A/4B show score/block rescue is weak; a stronger upstream representation is needed while KOST-KG can remain the protection layer. | highest chance to improve DB1 separation before DB2 confirm | requires new pre-registered training; must protect DB2 from leakage |
| 2 | AuxLocal-KOST | Existing aux local branch, patch generator, checkpoints, and diagnostics exist; useful as a Week5B smoke/prototype path. | medium if retrained/reworked; existing local EER is weak | prior local gate EER remains high; token leakage audit needed |
| 3 | FeatureMap-KOST | Conceptually good but no trusted hook/export contract yet. | unknown | preprocessing/projection mismatch |
| 4 | Minutiae/LocalDescriptor-KOST | Likely better domain robustness but current repo resources are not established. | high long-term | largest implementation cost |
| 5 | RAB-KOST-v2 | RAB has diagnostic EER gains but high variance/new FA/security gaps. | low-medium | known instability |
| 6 | Stop technical development and write failure-aware paper | Scientifically honest fallback if time is constrained. | paper salvage, not performance rescue | venue ceiling lower |
