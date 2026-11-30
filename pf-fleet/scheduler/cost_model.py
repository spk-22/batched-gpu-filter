"""Cost and Performance Model (Step 10, RQ4/E11).
Predicts execution time from fleet configuration:
  T_pred = (sum_i Nx_i * Nu_i * mean_steps_i) / (Throughput * Warp_Efficiency)
  T_filter = (sum_i Nx_i * steps_obs) * c_x
  T_total = T_filter + T_pred + T_aggregate
Provides online budget conversion:
  Steps_Available = (Budget_Time - Margin) * Throughput * Warp_Efficiency
"""

import numpy as np

class CostModel:
    def __init__(self, c_x: float = 0.08e-6, c_u: float = 0.06e-6, 
                 base_throughput: float = 1.2e8, margin_ratio: float = 0.10):
        self.c_x = c_x
        self.c_u = c_u
        self.base_throughput = base_throughput
        self.margin_ratio = margin_ratio
        self.fitted = False

    def fit_from_pilot(self, pilot_csv_path: str):
        """Fits c_x, c_u, and throughput constants from pilot_cpu.csv or gpu_benchmarks.csv."""
        import os, pandas as pd
        if os.path.exists(pilot_csv_path):
            df = pd.read_csv(pilot_csv_path)
            if "c_x_sec" in df.columns:
                self.c_x = float(df["c_x_sec"].median())
                self.c_u = float(df["c_u_sec"].median())
                self.base_throughput = float(df["particle_steps_per_sec"].median())
                self.fitted = True
                print(f"[CostModel] Fitted constants from {pilot_csv_path}:")
                print(f"  c_x: {self.c_x*1e6:.4f} us, c_u: {self.c_u*1e6:.4f} us, Throughput: {self.base_throughput:.2e} steps/s")

    def predict_runtime(self, Nx_array: np.ndarray, Nu_array: np.ndarray, 
                        obs_steps_array: np.ndarray, mean_horizon: float = 45.0,
                        warp_efficiency: float = 0.85) -> dict:
        """Predicts filter time, predict time, and total latency."""
        filter_steps = np.sum(Nx_array * obs_steps_array)
        t_filter = filter_steps * self.c_x

        predict_steps = np.sum(Nx_array * Nu_array * mean_horizon)
        eff_tp = self.base_throughput * warp_efficiency
        t_predict = predict_steps / max(1e6, eff_tp)

        t_aggregate = len(Nx_array) * 1.5e-5 # approx 15 us per component aggregation
        t_total = t_filter + t_predict + t_aggregate

        return {
            "t_filter_sec": float(t_filter),
            "t_predict_sec": float(t_predict),
            "t_aggregate_sec": float(t_aggregate),
            "t_total_sec": float(t_total),
            "total_particle_steps": int(filter_steps + predict_steps)
        }

    def compute_available_prediction_budget(self, T_interval: float, measured_filter_time: float, 
                                           warp_efficiency: float = 0.85) -> int:
        """Converts remaining interval time budget into particle-steps."""
        margin = T_interval * self.margin_ratio
        time_for_prediction = T_interval - measured_filter_time - margin
        if time_for_prediction <= 0:
            return 0
        eff_tp = self.base_throughput * warp_efficiency
        available_steps = int(time_for_prediction * eff_tp)
        return available_steps
