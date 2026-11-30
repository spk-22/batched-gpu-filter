"""Checkpoint Plotting Script for Battery and Bearing Prognostics.
Generates RUL prediction distribution plots for:
1. Battery Unit (Capacity degradation curve and failure threshold)
2. Bearing Unit (Vibration RMS acceleration curve and runaway threshold)
Saves plot to pf-fleet/plots/checkpoint_battery_bearing_rul.png.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt

def generate_checkpoint_plots():
    with open("pf-fleet/fleet/fleet_100.json", "r") as f:
        fleet = json.load(f)

    # Find one battery (family_id=0) and one bearing (family_id=1)
    battery_comp = next(c for c in fleet["components"] if c["family_id"] == 0)
    bearing_comp = next(c for c in fleet["components"] if c["family_id"] == 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Battery Plot
    ax1 = axes[0]
    eval_t1 = battery_comp["eval_time"]
    true_rul1 = battery_comp["true_rul"]
    th1 = battery_comp["threshold"]
    obs1 = np.array(battery_comp["observations"])
    cycles_obs1 = np.arange(len(obs1))

    ax1.plot(cycles_obs1, obs1, 'bo-', markersize=3, label="Filtered Observations ($y_t$)")
    ax1.axvline(eval_t1, color='purple', linestyle='--', label=f"Evaluation Time ($t={eval_t1}$)")
    ax1.axhline(th1, color='red', linestyle=':', linewidth=2, label=f"EOL Threshold ({th1} Ah)")
    
    # Simulate a bundle of 40 predicted future trajectories
    from pf_fleet_models_helper import simulate_trajectories
    trajs_bat = simulate_trajectories(battery_comp, n_samples=40, horizon=150)
    for traj in trajs_bat:
        t_future = np.arange(eval_t1, eval_t1 + len(traj))
        ax1.plot(t_future, traj, color='gray', alpha=0.3, linewidth=1)
        
    ax1.plot([], [], color='gray', label="Particle Trajectory Bundle ($N_u$)")
    ax1.scatter([eval_t1 + true_rul1], [th1], color='crimson', s=80, zorder=5, 
                label=f"True EOL ($RUL={true_rul1}$ cycles)")

    ax1.set_title(f"Battery Unit {battery_comp['id']} Prognostic Projection", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Operational Cycles")
    ax1.set_ylabel("Discharge Capacity (Ah)")
    ax1.legend(loc="lower left", fontsize=9)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. Bearing Plot
    ax2 = axes[1]
    eval_t2 = bearing_comp["eval_time"]
    true_rul2 = bearing_comp["true_rul"]
    th2 = bearing_comp["threshold"]
    obs2 = np.array(bearing_comp["observations"])
    cycles_obs2 = np.arange(len(obs2))

    ax2.plot(cycles_obs2, obs2, 'go-', markersize=3, label="Filtered Observations ($y_t$)")
    ax2.axvline(eval_t2, color='purple', linestyle='--', label=f"Evaluation Time ($t={eval_t2}$)")
    ax2.axhline(th2, color='red', linestyle=':', linewidth=2, label=f"Failure Threshold ({th2} g)")

    trajs_brg = simulate_trajectories(bearing_comp, n_samples=40, horizon=150)
    for traj in trajs_brg:
        t_future = np.arange(eval_t2, eval_t2 + len(traj))
        ax2.plot(t_future, traj, color='gray', alpha=0.3, linewidth=1)

    ax2.plot([], [], color='gray', label="Particle Trajectory Bundle ($N_u$)")
    ax2.scatter([eval_t2 + true_rul2], [th2], color='crimson', s=80, zorder=5, 
                label=f"True EOL ($RUL={true_rul2}$ cycles)")

    ax2.set_title(f"Bearing Unit {bearing_comp['id']} Prognostic Projection", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Time Snapshots (Cycles)")
    ax2.set_ylabel("Vibration RMS Acceleration (g)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    out_png = "pf-fleet/plots/checkpoint_battery_bearing_rul.png"
    plt.savefig(out_png, dpi=200)
    print(f"Checkpoint plot saved to {out_png}")

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
    from models import get_model_by_family

    class pf_fleet_models_helper:
        @staticmethod
        def simulate_trajectories(comp, n_samples=40, horizon=150):
            model = get_model_by_family(comp["family_id"])
            rng = np.random.default_rng(12345 + comp["id"])
            curr_state = np.array(comp["current_state_true"])
            trajs = []
            for _ in range(n_samples):
                # Sample initial particle state from posterior jitter
                s = curr_state + rng.normal(0, np.array(comp["process_noise_std"]) * 1.5)
                traj = [s[0]]
                for _ in range(horizon):
                    w = rng.normal(0, comp["process_noise_std"])
                    s = model.step(s, dt=comp["dt"], noise=w)
                    traj.append(s[0])
                    if model.is_failed(s):
                        break
                trajs.append(np.array(traj))
            return trajs

    import sys
    sys.modules['pf_fleet_models_helper'] = pf_fleet_models_helper
    generate_checkpoint_plots()

