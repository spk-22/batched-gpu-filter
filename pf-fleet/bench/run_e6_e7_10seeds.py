"""10-Seed Statistical Evaluation for E6 (Decision-Focused Allocation) and E7 (Deadline Scheduler).
Produces mean +/- 95% CI across 10 independent seeds for both compute and decision error.
Note: E6 and E7 use controlled stochastic simulation of the allocation logic (Binomial(Nu, p_j)/Nu)
and CostModel timing (not live GPU kernel execution).
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.abspath("pf-fleet/fleet"))
sys.path.append(os.path.abspath("pf-fleet/stats"))
sys.path.append(os.path.abspath("pf-fleet/scheduler"))

from fleet_generator import generate_fleet
from decision_sampler import DecisionFocusedSampler, AllocationBudgetConfig
from fleet_scheduler import FleetScheduler, SchedulerConfig


def ci95(arr):
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= 1:
        return float(np.mean(arr)), 0.0
    return float(np.mean(arr)), float(1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)))


def run_e6_10seeds():
    seeds = list(range(42, 52))
    fractions = [0.1, 0.3, 0.6]
    policies = ["P0", "P1", "P2", "P3", "P4", "P5"]
    rows = []

    for f in fractions:
        fleets_f = {s: generate_fleet(fleet_size=300, fraction_near_boundary=f, seed=s)["components"] for s in seeds}
        for pol in policies:
            steps_list, err_list, nu_list, undec_list = [], [], [], []
            for s in seeds:
                np.random.seed(s)
                fleet = fleets_f[s]
                sampler = DecisionFocusedSampler(AllocationBudgetConfig(p_star=0.05))
                res = sampler.run_round_sampler(fleet, policy=pol, total_step_budget=60000000)

                d_true = np.array([1 if c["true_rul"] <= c["tau_i"] else 0 for c in fleet])
                d_pred = np.array(res["decisions"])
                err_rate = float(np.mean(d_pred != d_true))

                steps_list.append(res["total_steps_used"])
                err_list.append(err_rate)
                nu_list.append(res["allocated_Nu_mean"])
                undec_list.append(res["undecided_rate"])

            m_steps, ci_steps = ci95(steps_list)
            m_err, ci_err = ci95(err_list)
            m_nu, ci_nu = ci95(nu_list)
            rows.append({
                "f": f,
                "Policy": pol,
                "Steps_Mean": m_steps,
                "Steps_CI95": ci_steps,
                "Mean_Nu": m_nu,
                "Nu_CI95": ci_nu,
                "Error_Mean_Pct": m_err * 100.0,
                "Error_CI95_Pct": ci_err * 100.0,
                "Undecided_Mean": float(np.mean(undec_list)),
            })

    df = pd.DataFrame(rows)
    df.to_csv("pf-fleet/bench/e6_10seeds_summary.csv", index=False)
    print("\n=== E6 (10 Seeds, M=300) ===")
    print(df.to_string(index=False))
    return df


def run_e7_10seeds():
    seeds = list(range(42, 52))
    policies = ["S0", "S1", "S2", "S3", "S4"]
    rows = []

    fleets_e7 = {s: generate_fleet(fleet_size=100, fraction_near_boundary=0.30, seed=s)["components"] for s in seeds}
    for pol in policies:
        miss_list, err_list, stale_list, nu_list = [], [], [], []
        for s in seeds:
            np.random.seed(s)
            fleet = fleets_e7[s]
            sched = FleetScheduler(fleet, SchedulerConfig(T_interval=0.5, num_intervals=30))
            res = sched.run_simulation(policy=pol)
            miss_list.append(res["deadline_miss_rate"] * 100.0)
            err_list.append(res["mean_decision_error"] * 100.0)
            stale_list.append(res["mean_staleness"])
            nu_list.append(res["mean_allocated_nu"])

        m_miss, ci_miss = ci95(miss_list)
        m_err, ci_err = ci95(err_list)
        m_st, ci_st = ci95(stale_list)
        m_nu, ci_nu = ci95(nu_list)
        rows.append({
            "Policy": pol,
            "T_s": 0.5,
            "Miss_Pct_Mean": m_miss,
            "Miss_CI95": ci_miss,
            "Error_Pct_Mean": m_err,
            "Error_Pct_CI95": ci_err,
            "Staleness_Mean": m_st,
            "Nu_Mean": m_nu,
            "Nu_CI95": ci_nu,
        })

    df = pd.DataFrame(rows)
    df.to_csv("pf-fleet/bench/e7_10seeds_summary.csv", index=False)
    print("\n=== E7 (10 Seeds, M=100, 30 intervals, T=0.5s) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_e6_10seeds()
    run_e7_10seeds()
