from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CHAOS_EPS = 1e-9


@dataclass(frozen=True)
class ChaosMap:
    name: str
    param_range: tuple[float, float]
    default_param: float

    def step(self, x: float, param: float) -> float:
        if self.name == "logistic":
            return logistic_map(x, param)
        if self.name == "tent":
            return tent_map(x, param)
        if self.name == "pwlcm":
            return pwlcm(x, param)
        raise ValueError(f"unsupported chaos map: {self.name}")

    def derivative(self, x: float, param: float) -> float:
        if self.name == "logistic":
            return logistic_derivative(x, param)
        if self.name == "tent":
            return tent_derivative(x, param)
        if self.name == "pwlcm":
            return pwlcm_derivative(x, param)
        raise ValueError(f"unsupported chaos map: {self.name}")


def _clip_unit_interval(x: float) -> float:
    return float(np.clip(x, CHAOS_EPS, 1.0 - CHAOS_EPS))


def logistic_map(x: float, r: float) -> float:
    x = _clip_unit_interval(x)
    r = float(np.clip(r, 3.57, 4.0))
    return _clip_unit_interval(r * x * (1.0 - x))


def logistic_derivative(x: float, r: float) -> float:
    x = _clip_unit_interval(x)
    r = float(np.clip(r, 3.57, 4.0))
    return abs(r * (1.0 - 2.0 * x))


def tent_map(x: float, mu: float) -> float:
    x = _clip_unit_interval(x)
    mu = float(np.clip(mu, 1.8, 2.0))
    if x < 0.5:
        return _clip_unit_interval(mu * x)
    return _clip_unit_interval(mu * (1.0 - x))


def tent_derivative(x: float, mu: float) -> float:
    _ = _clip_unit_interval(x)
    mu = float(np.clip(mu, 1.8, 2.0))
    return abs(mu)


def pwlcm(x: float, p: float) -> float:
    x = _clip_unit_interval(x)
    p = float(np.clip(p, 0.05, 0.45))

    if 0.0 <= x < p:
        y = x / p
    elif p <= x < 0.5:
        y = (x - p) / (0.5 - p)
    elif 0.5 <= x < 1.0 - p:
        y = (1.0 - p - x) / (0.5 - p)
    else:
        y = (1.0 - x) / p
    return _clip_unit_interval(y)


def pwlcm_derivative(x: float, p: float) -> float:
    x = _clip_unit_interval(x)
    p = float(np.clip(p, 0.05, 0.45))

    if 0.0 <= x < p:
        value = 1.0 / p
    elif p <= x < 0.5:
        value = 1.0 / (0.5 - p)
    elif 0.5 <= x < 1.0 - p:
        value = -1.0 / (0.5 - p)
    else:
        value = -1.0 / p
    return abs(value)


CHAOS_MAPS = {
    "logistic": ChaosMap(name="logistic", param_range=(3.70, 3.99), default_param=3.99),
    "tent": ChaosMap(name="tent", param_range=(1.90, 1.999), default_param=1.99),
    "pwlcm": ChaosMap(name="pwlcm", param_range=(0.08, 0.42), default_param=0.23),
}


def get_chaos_map(name: str) -> ChaosMap:
    key = str(name).lower()
    if key not in CHAOS_MAPS:
        raise KeyError(f"unknown chaos map: {name}")
    return CHAOS_MAPS[key]
