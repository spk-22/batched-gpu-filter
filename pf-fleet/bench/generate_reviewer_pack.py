"""Generates complete reviewer evidence pack for Items 1-6."""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.append("pf-fleet/fleet")
sys.path.append("pf-fleet/stats")
sys.path.append("pf-fleet/scheduler")

from fleet_generator import generate_fleet
from decision_sampler import DecisionFocusedSampler, AllocationBudgetConfig, compute_optimal_nu
from fleet_scheduler import FleetScheduler, SchedulerConfig

# 1. E7: M=1000 across T in {0.5, 0.25, 0.1} for 10 seeds + S4 Nu distribution
seeds = list(range(42, 52))
fleets_1000 = {s: generate_fleet(fleet_size=1000, fraction_near_boundary=0.30, seed=s)["components"] for s in seeds}
e7_rows = []
for T_val in [0.5, 0.25, 0.1]:
    for pol in ["S0", "S1", "S2", "S3", "S4"]:
        for s in seeds:
            np.random.seed(s)
            sc = FleetScheduler(fleets_1000[s], SchedulerConfig(T_interval=T_val, num_intervals=10))
            res = sc.run_simulation(policy=pol)
            e7_rows.append({
                "M": 1000, "T_s": T_val, "Policy": pol, "Seed": s,
                "Miss_Rate": res["deadline_miss_rate"],
                "Decision_Error": res["mean_decision_error"],
                "Staleness": res["mean_staleness"],
                "Mean_Nu": res["mean_allocated_nu"],
            })

df_e7_ps = pd.DataFrame(e7_rows)
df_e7_ps.to_csv("pf-fleet/bench/e7_m1000_per_seed.csv", index=False)
print("=== E7 M=1000 SUMMARY (10 SEEDS) ===")
print(df_e7_ps.groupby(["T_s", "Policy"])[["Miss_Rate", "Decision_Error", "Staleness", "Mean_Nu"]].agg(["mean", "std"]).to_string())

# Inspect S4 single run Nu distribution at M=1000, T=0.5, 0.25, 0.1
for T_val in [0.5, 0.25, 0.1]:
    sc = FleetScheduler(fleets_1000[42], SchedulerConfig(T_interval=T_val, num_intervals=1))
    t_f = 1000 * 300 * sc.cost_model.c_x
    b_s = sc.cost_model.compute_available_prediction_budget(T_val, t_f)
    sr = sc.sampler.run_round_sampler(fleets_1000[42], policy="P5", total_step_budget=b_s)
    nus = np.array(sr["allocated_Nu"])
    vals, cnts = np.unique(nus, return_counts=True)
    print(f"S4 Nu dist (M=1000, T={T_val}, b_steps={b_s:,}): {dict(zip(vals.tolist(), cnts.tolist()))}")

# 2. E6: Per-seed CSV + 10-bin P_true histogram per f
e6_ps_rows = []
for f in [0.1, 0.3, 0.6]:
    fleets_300 = {s: generate_fleet(fleet_size=300, fraction_near_boundary=f, seed=s)["components"] for s in seeds}
    # 10-bin histogram of p_true for seed 42
    p_trues = []
    for c in fleets_300[42]:
        tr, tau = c["true_rul"], c["tau_i"]
        if tr <= tau - 10: p_trues.append(0.98)
        elif tr >= tau + 10: p_trues.append(0.002)
        else: p_trues.append(float(np.clip(0.05 + (tau - tr) * 0.008, 0.01, 0.20)))
    hist, edges = np.histogram(p_trues, bins=np.linspace(0, 1, 11))
    print(f"\nE6 p_true 10-bin histogram (f={f}, seed=42): {dict(zip([f'{edges[i]:.1f}-{edges[i+1]:.1f}' for i in range(10)], hist.tolist()))}")

    for pol in ["P0", "P1", "P2", "P3", "P4", "P5"]:
        for s in seeds:
            np.random.seed(s)
            sampler = DecisionFocusedSampler(AllocationBudgetConfig(p_star=0.05))
            res = sampler.run_round_sampler(fleets_300[s], policy=pol, total_step_budget=60000000)
            d_true = np.array([1 if c["true_rul"] <= c["tau_i"] else 0 for c in fleets_300[s]])
            err = float(np.mean(np.array(res["decisions"]) != d_true))
            e6_ps_rows.append({
                "f": f, "Policy": pol, "Seed": s,
                "Steps": res["total_steps_used"], "Mean_Nu": res["allocated_Nu_mean"],
                "Decision_Error": err, "Undecided_Rate": res["undecided_rate"]
            })

pd.DataFrame(e6_ps_rows).to_csv("pf-fleet/bench/e6_10seeds_per_seed.csv", index=False)

# 3. E5: Empirical variance ratios from actual particle predictions (res_gpu_m1_fp64.json)
fleet100 = json.load(open("pf-fleet/fleet/fleet_100.json"))["components"]
gpu100 = json.load(open("pf-fleet/gpu/res_gpu_m1_fp64.json"))["results"]
print("\n=== E5 EMPIRICAL RATIOS FROM REAL PARTICLE PREDICTIONS (res_gpu_m1_fp64.json, Nx=300, Nu=20) ===")
for fam in ["Battery", "Bearing", "Turbofan", "CrackGrowth"]:
    sb = [g["sigma_b2"] for c, g in zip(fleet100, gpu100) if c["family_name"] == fam]
    sw = [g["sigma_w2"] for c, g in zip(fleet100, gpu100) if c["family_name"] == fam]
    med_b, med_w = float(np.median(sb)), float(np.median(sw))
    nu_ex = compute_optimal_nu(med_b, med_w, 0.08e-6, 0.06e-6, pad_to_warp=False)
    print(f"{fam}: median sigma_b2={med_b:.6f}, median sigma_w2={med_w:.6f}, ratio={med_w/max(1e-12,med_b):.1f}, Nu*_exact={nu_ex}")

# 5. E4: Coverage by P bin
ref100 = json.load(open("pf-fleet/reference/reference_fleet_100.json"))["components"]
p_ref = np.array([c["P_hat_ref"] for c in ref100])
p_gpu = np.array([g["P_hat"] for g in gpu100])
se_c = np.array([g["SE_cluster"] for g in gpu100])
se_n = np.array([g["SE_naive"] for g in gpu100])
print("\n=== E4 COVERAGE BY P BIN (Nx=300, Nu=20 vs Ref Nx=5000, Nu=50) ===")
bins = [(0.0, 0.05), (0.05, 0.20), (0.20, 0.80), (0.80, 1.01)]
for lo, hi in bins:
    mask = (p_ref >= lo) & (p_ref < hi)
    if np.sum(mask) == 0:
        continue
    cov_c = np.mean(np.abs(p_gpu[mask] - p_ref[mask]) <= 1.96 * se_c[mask]) * 100
    cov_n = np.mean(np.abs(p_gpu[mask] - p_ref[mask]) <= 1.96 * se_n[mask]) * 100
    print(f"Bin [{lo:.2f}, {hi:.2f}): n={int(np.sum(mask))}, SE_cluster={cov_c:.1f}%, SE_naive={cov_n:.1f}%")

# 6. fleet_100.json family order
print("\nfleet_100.json first 12 families:", [c["family_name"] for c in fleet100[:12]])
