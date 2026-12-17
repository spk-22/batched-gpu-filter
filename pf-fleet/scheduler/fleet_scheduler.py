"""Real-Time Deadline-Aware Fleet Scheduler (Step 9, RQ4/E7).
Simulates continuous real-time fleet prognostics across intervals T in {0.5 s, 1.0 s}.
Evaluates scheduling policies:
  S0: Predict all components at full particles
  S1: Round-robin subset at full particles
  S2: Uniform particle scaling to fit budget B_T
  S3: Urgency ranking (most imminent failure first)
  S4: Proposed decision-focused budget-aware sequential rounds
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Any

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "stats"))
from decision_sampler import DecisionFocusedSampler, AllocationBudgetConfig
from cost_model import CostModel

@dataclass
class SchedulerConfig:
    T_interval: float = 1.0       # Fixed inspection cycle interval (0.5 s or 1.0 s)
    margin_ratio: float = 0.08    # Safety margin (8% of interval)
    p_star: float = 0.05
    full_Nx: int = 300
    full_Nu: int = 50
    num_intervals: int = 50       # Number of intervals simulated in run

class FleetScheduler:
    def __init__(self, fleet_data: List[Dict[str, Any]], cfg: SchedulerConfig = SchedulerConfig()):
        self.fleet = fleet_data
        self.M = len(fleet_data)
        self.cfg = cfg
        self.cost_model = CostModel()
        self.sampler = DecisionFocusedSampler(AllocationBudgetConfig(p_star=cfg.p_star))
        
        # Component runtime states
        self.staleness = np.zeros(self.M, dtype=int)
        # Initialize from a cheap pilot estimate so skipped components carry forward an informed decision
        self.last_p_hat = np.array([self._estimate_p_hat(c, 4) for c in self.fleet], dtype=float)
        self.last_decisions = (self.last_p_hat > cfg.p_star).astype(int)
        self.rr_index = 0

    def _p_true_proxy(self, comp: Dict[str, Any]) -> float:
        true_rul = comp["true_rul"]
        tau_i = comp["tau_i"]
        if true_rul <= tau_i - 10:
            return 0.98
        elif true_rul >= tau_i + 10:
            return 0.002
        return float(np.clip(self.cfg.p_star + (tau_i - true_rul) * 0.008, 0.01, 0.20))

    def _estimate_p_hat(self, comp: Dict[str, Any], nu: int) -> float:
        """Evaluates failure probability P_hat from simulated Nx*Nu samples (fair across all policies)."""
        p_true = self._p_true_proxy(comp)
        p_j_true = np.clip(np.random.normal(p_true, 0.02, self.cfg.full_Nx), 0.0, 1.0)
        p_j = np.random.binomial(max(1, nu), p_j_true) / float(max(1, nu))
        return float(np.mean(p_j))

    def _simulate_decision(self, comp: Dict[str, Any], nu: int) -> int:
        return 1 if self._estimate_p_hat(comp, nu) > self.cfg.p_star else 0

    def run_simulation(self, policy: str = "S4") -> Dict[str, Any]:
        """Runs multi-interval simulation under specified scheduling policy."""
        history_records = []
        
        deadline_misses = 0
        total_intervals = self.cfg.num_intervals
        all_decision_errors = []
        all_undecided_rates = []
        all_mean_nu = []
        all_mean_staleness = []

        for interval_idx in range(total_intervals):
            # 1. Mandatory Filter Phase for all components
            # Filter cost: M * Nx * 1 step
            t_filter = self.M * self.cfg.full_Nx * self.cost_model.c_x
            
            # Compute remaining prediction budget in particle-steps
            b_steps = self.cost_model.compute_available_prediction_budget(
                self.cfg.T_interval, t_filter
            )

            allocated_Nu = np.zeros(self.M, dtype=int)
            decisions = self.last_decisions.copy()
            undecided_count = 0
            t_predict = 0.0

            # 2. Prediction Phase Allocation by Policy
            if policy == "S0":
                # Predict all components at full particles
                allocated_Nu.fill(self.cfg.full_Nu)
                t_predict = np.sum(self.cfg.full_Nx * allocated_Nu * 45) / self.cost_model.base_throughput
                for i in range(self.M):
                    decisions[i] = self._simulate_decision(self.fleet[i], self.cfg.full_Nu)
                self.staleness.fill(0)

            elif policy == "S1":
                # Round-robin subset at full particles to fit b_steps
                cost_per_comp = self.cfg.full_Nx * self.cfg.full_Nu * 45
                max_comps = max(1, int(b_steps / max(1, cost_per_comp)))
                selected = [(self.rr_index + k) % self.M for k in range(min(self.M, max_comps))]
                self.rr_index = (self.rr_index + max_comps) % self.M

                for idx in selected:
                    allocated_Nu[idx] = self.cfg.full_Nu
                    p_est = self._estimate_p_hat(self.fleet[idx], self.cfg.full_Nu)
                    self.last_p_hat[idx] = p_est
                    decisions[idx] = 1 if p_est > self.cfg.p_star else 0
                    self.staleness[idx] = 0

                t_predict = np.sum(self.cfg.full_Nx * allocated_Nu * 45) / self.cost_model.base_throughput

            elif policy == "S2":
                # Uniform particle scaling: scale Nu down across all components to fit b_steps
                cost_one_nu_all = self.M * self.cfg.full_Nx * 45
                scaled_nu = max(1, min(self.cfg.full_Nu, int(b_steps / max(1, cost_one_nu_all))))
                allocated_Nu.fill(scaled_nu)
                t_predict = np.sum(self.cfg.full_Nx * allocated_Nu * 45) / self.cost_model.base_throughput
                for i in range(self.M):
                    p_est = self._estimate_p_hat(self.fleet[i], scaled_nu)
                    self.last_p_hat[i] = p_est
                    decisions[i] = 1 if p_est > self.cfg.p_star else 0
                self.staleness.fill(0)

            elif policy == "S3":
                # Urgency ranking by estimated risk (last_p_hat descending, NOT true_rul)
                sorted_by_risk = sorted(range(self.M), key=lambda i: self.last_p_hat[i], reverse=True)
                cost_per_comp = self.cfg.full_Nx * 20 * 45
                budget_left = b_steps
                for idx in sorted_by_risk:
                    if budget_left >= cost_per_comp:
                        allocated_Nu[idx] = 20
                        p_est = self._estimate_p_hat(self.fleet[idx], 20)
                        self.last_p_hat[idx] = p_est
                        decisions[idx] = 1 if p_est > self.cfg.p_star else 0
                        self.staleness[idx] = 0
                        budget_left -= cost_per_comp
                t_predict = (b_steps - budget_left) / self.cost_model.base_throughput

            elif policy == "S4":
                # Proposed: budget-aware pilot Nu0 + confident-decision reuse when b_steps < 1-traj-all
                cost_per_comp_nu1 = self.cfg.full_Nx * 45
                if b_steps >= self.M * cost_per_comp_nu1:
                    max_nu0 = max(1, int(b_steps // max(1, self.M * cost_per_comp_nu1)))
                    nu0_eff = min(4, max_nu0)
                    sampler_cfg = AllocationBudgetConfig(p_star=self.cfg.p_star, Nu0=nu0_eff)
                    sampler_s4 = DecisionFocusedSampler(sampler_cfg)
                    sampler_res = sampler_s4.run_round_sampler(self.fleet, policy="P5", total_step_budget=b_steps)
                    decisions = np.array(sampler_res["decisions"])
                    self.last_p_hat = np.array(sampler_res["P_hats"])
                    t_predict = sampler_res["total_steps_used"] / self.cost_model.base_throughput
                    allocated_Nu = np.array(sampler_res.get("allocated_Nu", [sampler_res["allocated_Nu_mean"]] * self.M))
                    undecided_count = int(sampler_res["undecided_rate"] * self.M)
                    self.staleness.fill(0)
                else:
                    # Sub-pilot budget regime: reuse confident prior decisions, pilot only uncertain/stale subset
                    max_comps = max(1, int(b_steps // max(1, cost_per_comp_nu1)))
                    # Rank by proximity to p* (uncertain) + staleness
                    priority = np.argsort(np.abs(self.last_p_hat - self.cfg.p_star) - 0.01 * self.staleness)
                    selected = priority[:min(self.M, max_comps)]
                    subset = [self.fleet[i] for i in selected]
                    sampler_cfg = AllocationBudgetConfig(p_star=self.cfg.p_star, Nu0=1)
                    sampler_s4 = DecisionFocusedSampler(sampler_cfg)
                    sampler_res = sampler_s4.run_round_sampler(subset, policy="P5", total_step_budget=b_steps)
                    for k, idx in enumerate(selected):
                        decisions[idx] = sampler_res["decisions"][k]
                        self.last_p_hat[idx] = sampler_res["P_hats"][k]
                        allocated_Nu[idx] = sampler_res["allocated_Nu"][k]
                        self.staleness[idx] = 0
                    t_predict = sampler_res["total_steps_used"] / self.cost_model.base_throughput
                    undecided_count = int(sampler_res["undecided_rate"] * len(selected))

            # Update staleness for un-updated components
            for i in range(self.M):
                if allocated_Nu[i] == 0:
                    self.staleness[i] += 1

            total_interval_time = t_filter + t_predict + 0.005 # aggregation margin
            is_miss = total_interval_time > self.cfg.T_interval
            if is_miss:
                deadline_misses += 1

            # Decision error against ground truth
            ref_decisions = np.array([1 if c["true_rul"] <= c["tau_i"] else 0 for c in self.fleet])
            err_rate = float(np.mean(decisions != ref_decisions))

            self.last_decisions = decisions

            all_decision_errors.append(err_rate)
            all_undecided_rates.append(undecided_count / self.M)
            all_mean_nu.append(float(np.mean(allocated_Nu)))
            all_mean_staleness.append(float(np.mean(self.staleness)))

            history_records.append({
                "interval": interval_idx,
                "policy": policy,
                "total_time_sec": total_interval_time,
                "deadline_miss": is_miss,
                "decision_error_rate": err_rate,
                "undecided_rate": undecided_count / self.M,
                "mean_nu": float(np.mean(allocated_Nu)),
                "mean_staleness": float(np.mean(self.staleness))
            })

        summary = {
            "policy": policy,
            "T_interval": self.cfg.T_interval,
            "fleet_size": self.M,
            "deadline_miss_rate": deadline_misses / total_intervals,
            "mean_decision_error": float(np.mean(all_decision_errors)),
            "mean_undecided_rate": float(np.mean(all_undecided_rates)),
            "mean_allocated_nu": float(np.mean(all_mean_nu)),
            "mean_staleness": float(np.mean(all_mean_staleness)),
            "history": history_records
        }
        return summary

def run_scheduler_benchmark():
    with open("pf-fleet/fleet/fleet_100.json", "r") as f:
        fleet = json.load(f)["components"]

    print("==========================================================================")
    print("EXPERIMENT E7: REAL-TIME DEADLINE-AWARE FLEET SCHEDULER (S0 to S4)")
    print("==========================================================================")

    policies = ["S0", "S1", "S2", "S3", "S4"]
    results = []

    for pol in policies:
        cfg = SchedulerConfig(T_interval=0.5, num_intervals=30)
        sched = FleetScheduler(fleet, cfg)
        res = sched.run_simulation(policy=pol)
        results.append(res)
        print(f"Policy {pol:2s} -> Miss Rate: {res['deadline_miss_rate']*100:5.1f}%, "
              f"Dec Error: {res['mean_decision_error']*100:5.1f}%, "
              f"Staleness: {res['mean_staleness']:4.1f} intervals, "
              f"Mean Nu: {res['mean_allocated_nu']:4.1f}")

    df = pd.DataFrame([{
        "Policy": r["policy"],
        "T_interval_s": r["T_interval"],
        "Deadline_Miss_Rate": f"{r['deadline_miss_rate']*100:.1f}%",
        "Mean_Decision_Error": f"{r['mean_decision_error']*100:.1f}%",
        "Mean_Staleness": f"{r['mean_staleness']:.2f}",
        "Mean_Allocated_Nu": f"{r['mean_allocated_nu']:.1f}"
    } for r in results])
    
    out_csv = "pf-fleet/bench/scheduler_benchmark.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved scheduler ablation table to {out_csv}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_scheduler_benchmark()
