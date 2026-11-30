"""Prognostics Model Families in Python.
Implements 4 core degradation models:
1. Battery (Capacity fade, dual-exponential / state-space)
2. Bearing (Vibration health index exponential runaway)
3. Turbofan (Normalized health degradation index)
4. Crack Growth (Paris' Law cyclic fatigue)
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, Any

# Family Identifiers
FAMILY_BATTERY = 0
FAMILY_BEARING = 1
FAMILY_TURBOFAN = 2
FAMILY_CRACK = 3

@dataclass
class ModelParams:
    family_id: int
    name: str
    threshold: float
    is_lower_threshold: bool  # True if failure occurs when state <= threshold (e.g. Battery, Turbofan)
    dt: float
    process_noise_std: np.ndarray
    measurement_noise_std: float
    default_state_init: np.ndarray

class BaseModel:
    def __init__(self, params: ModelParams):
        self.params = params

    def step(self, state: np.ndarray, dt: float, noise: np.ndarray = None) -> np.ndarray:
        raise NotImplementedError

    def observe(self, state: np.ndarray, noise: float = 0.0) -> float:
        raise NotImplementedError

    def is_failed(self, state: np.ndarray) -> bool:
        scalar = state[0]
        if self.params.is_lower_threshold:
            return scalar <= self.params.threshold
        else:
            return scalar >= self.params.threshold

# 1. Battery Model
class BatteryModel(BaseModel):
    """
    Capacity fade model:
    State x = [Capacity (Ah), fade_rate (Ah/cycle)]
    C_{k+1} = C_k - fade_rate * dt + w_c
    fade_rate_{k+1} = fade_rate_k * (1 + alpha) + w_f
    Threshold: 1.40 Ah (EOL)
    """
    def __init__(self, alpha: float = 0.002, threshold: float = 1.40):
        params = ModelParams(
            family_id=FAMILY_BATTERY,
            name="Battery",
            threshold=threshold,
            is_lower_threshold=True,
            dt=1.0,
            process_noise_std=np.array([0.002, 0.0001]),
            measurement_noise_std=0.015,
            default_state_init=np.array([1.85, 0.0025])
        )
        super().__init__(params)
        self.alpha = alpha

    def step(self, state: np.ndarray, dt: float = 1.0, noise: np.ndarray = None) -> np.ndarray:
        cap, rate = state[0], state[1]
        w = noise if noise is not None else np.zeros(2)
        new_rate = rate * (1.0 + self.alpha * dt) + w[1]
        new_cap = cap - rate * dt + w[0]
        return np.array([new_cap, max(1e-6, new_rate)])

    def observe(self, state: np.ndarray, noise: float = 0.0) -> float:
        return state[0] + noise

# 2. Bearing Model
class BearingModel(BaseModel):
    """
    Exponential vibration / RMS health index model:
    State x = [RMS_vibration (g), growth_factor beta]
    h_{k+1} = h_k * exp(beta * dt) + w_h
    beta_{k+1} = beta_k + w_beta
    Threshold: 0.35 g (runaway defect threshold)
    """
    def __init__(self, threshold: float = 0.35):
        params = ModelParams(
            family_id=FAMILY_BEARING,
            name="Bearing",
            threshold=threshold,
            is_lower_threshold=False,
            dt=1.0,
            process_noise_std=np.array([0.001, 0.0002]),
            measurement_noise_std=0.010,
            default_state_init=np.array([0.065, 0.018])
        )
        super().__init__(params)

    def step(self, state: np.ndarray, dt: float = 1.0, noise: np.ndarray = None) -> np.ndarray:
        h, beta = state[0], state[1]
        w = noise if noise is not None else np.zeros(2)
        new_beta = beta + w[1]
        new_h = h * np.exp(beta * dt) + w[0]
        return np.array([max(1e-4, new_h), new_beta])

    def observe(self, state: np.ndarray, noise: float = 0.0) -> float:
        return state[0] + noise

# 3. Turbofan Model
class TurbofanModel(BaseModel):
    """
    Normalized health index model (C-MAPSS inspired):
    State x = [HI (1.0 -> 0.0), degradation_rate]
    HI_{k+1} = HI_k - degradation_rate * dt + w_hi
    degradation_rate_{k+1} = degradation_rate_k * 1.001 + w_d
    Threshold: 0.0 (Failure)
    """
    def __init__(self, threshold: float = 0.0):
        params = ModelParams(
            family_id=FAMILY_TURBOFAN,
            name="Turbofan",
            threshold=threshold,
            is_lower_threshold=True,
            dt=1.0,
            process_noise_std=np.array([0.001, 0.00005]),
            measurement_noise_std=0.020,
            default_state_init=np.array([1.0, 0.004])
        )
        super().__init__(params)

    def step(self, state: np.ndarray, dt: float = 1.0, noise: np.ndarray = None) -> np.ndarray:
        hi, rate = state[0], state[1]
        w = noise if noise is not None else np.zeros(2)
        new_rate = rate * 1.001 + w[1]
        new_hi = hi - rate * dt + w[0]
        return np.array([new_hi, max(1e-6, new_rate)])

    def observe(self, state: np.ndarray, noise: float = 0.0) -> float:
        return state[0] + noise

# 4. Crack Growth Model (Paris' Law)
class CrackModel(BaseModel):
    """
    Paris' Law: da/dN = C * (Delta_sigma * sqrt(pi * a) * Y)^m
    State x = [crack_length a (m), stress_amplitude Delta_sigma (MPa)]
    Threshold: 0.050 m (50 mm critical length)
    """
    def __init__(self, C: float = 1.5e-11, m: float = 3.2, Y: float = 1.12, threshold: float = 0.050):
        params = ModelParams(
            family_id=FAMILY_CRACK,
            name="CrackGrowth",
            threshold=threshold,
            is_lower_threshold=False,
            dt=100.0, # cycles per step
            process_noise_std=np.array([1e-5, 0.1]),
            measurement_noise_std=5e-4,
            default_state_init=np.array([0.005, 120.0])
        )
        super().__init__(params)
        self.C = C
        self.m = m
        self.Y = Y

    def step(self, state: np.ndarray, dt: float = 100.0, noise: np.ndarray = None) -> np.ndarray:
        a, sigma = state[0], state[1]
        w = noise if noise is not None else np.zeros(2)
        # Delta K = Delta_sigma * sqrt(pi * a) * Y
        delta_k = max(0.1, sigma * np.sqrt(np.pi * max(1e-6, a)) * self.Y)
        da = self.C * (delta_k ** self.m) * dt + w[0]
        new_a = a + max(0.0, da)
        new_sigma = sigma + w[1]
        return np.array([new_a, new_sigma])

    def observe(self, state: np.ndarray, noise: float = 0.0) -> float:
        return state[0] + noise

def get_model_by_family(family_id: int) -> BaseModel:
    if family_id == FAMILY_BATTERY:
        return BatteryModel()
    elif family_id == FAMILY_BEARING:
        return BearingModel()
    elif family_id == FAMILY_TURBOFAN:
        return TurbofanModel()
    elif family_id == FAMILY_CRACK:
        return CrackModel()
    else:
        raise ValueError(f"Unknown family id: {family_id}")

