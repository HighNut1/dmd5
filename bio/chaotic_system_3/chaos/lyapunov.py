from __future__ import annotations

import numpy as np

from bio.chaotic_system_3.chaos.chaos_maps import get_chaos_map


def estimate_lyapunov_exponent(
    map_name: str,
    initial_state: float,
    parameter: float,
    burn_in: int = 1000,
    num_steps: int = 5000,
) -> float:
    chaos_map = get_chaos_map(map_name)
    x = float(initial_state)

    for _ in range(int(burn_in)):
        x = chaos_map.step(x, parameter)

    total = 0.0
    for _ in range(int(num_steps)):
        derivative = max(float(chaos_map.derivative(x, parameter)), 1e-12)
        total += np.log(derivative)
        x = chaos_map.step(x, parameter)

    return float(total / max(int(num_steps), 1))


def lyapunov_is_positive(
    map_name: str,
    initial_state: float,
    parameter: float,
    burn_in: int = 1000,
    num_steps: int = 5000,
) -> bool:
    return bool(
        estimate_lyapunov_exponent(
            map_name=map_name,
            initial_state=initial_state,
            parameter=parameter,
            burn_in=burn_in,
            num_steps=num_steps,
        )
        > 0.0
    )
