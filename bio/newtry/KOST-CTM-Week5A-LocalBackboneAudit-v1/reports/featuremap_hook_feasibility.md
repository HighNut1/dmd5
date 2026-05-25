# Feature-map Hook Feasibility

- H1_hook_feasible: `False`
- G2_hook_feasible: `False`
- auxiliary_hook_feasible: `True`
- recommended_layer: `auxiliary local branch output or explicitly exported RAB/aux token, not ad hoc H1/G2 layer hook`
- token_shape: `unknown until Week5B smoke export`
- integration_risk: `medium-high: preprocessing/projection mismatch risk if hooks are guessed`
