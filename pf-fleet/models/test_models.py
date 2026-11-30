"""Unit test verifying noise-free trajectories across the 4 model families.
"""

import numpy as np
from models import BatteryModel, BearingModel, TurbofanModel, CrackModel

def test_noise_free_propagation():
    print("Testing noise-free trajectory propagation...")
    
    # 1. Battery: initial [1.85, 0.0025]
    bm = BatteryModel()
    s = bm.params.default_state_init.copy()
    steps = 50
    for k in range(steps):
        s = bm.step(s, dt=1.0, noise=np.zeros(2))
    assert 1.40 < s[0] < 1.85, f"Battery capacity out of bounds: {s[0]}"
    print(f"  [PASS] Battery after 50 steps: Cap = {s[0]:.4f} Ah, rate = {s[1]:.6f}")

    # 2. Bearing: initial [0.065, 0.018]
    brm = BearingModel()
    s = brm.params.default_state_init.copy()
    for k in range(steps):
        s = brm.step(s, dt=1.0, noise=np.zeros(2))
    assert s[0] > 0.065, f"Bearing vibration didn't grow: {s[0]}"
    print(f"  [PASS] Bearing after 50 steps: RMS = {s[0]:.4f} g, beta = {s[1]:.6f}")

    # 3. Turbofan: initial [1.0, 0.004]
    tm = TurbofanModel()
    s = tm.params.default_state_init.copy()
    for k in range(steps):
        s = tm.step(s, dt=1.0, noise=np.zeros(2))
    assert 0.0 < s[0] < 1.0, f"Turbofan HI out of bounds: {s[0]}"
    print(f"  [PASS] Turbofan after 50 steps: HI = {s[0]:.4f}, rate = {s[1]:.6f}")

    # 4. Crack: initial [0.005, 120.0]
    cm = CrackModel()
    s = cm.params.default_state_init.copy()
    for k in range(steps):
        s = cm.step(s, dt=100.0, noise=np.zeros(2))
    assert s[0] > 0.005, f"Crack didn't grow: {s[0]}"
    print(f"  [PASS] Crack after 50 steps: length = {s[0]*1000:.2f} mm")

    print("All model noise-free tests passed successfully!")

if __name__ == "__main__":
    test_noise_free_propagation()

