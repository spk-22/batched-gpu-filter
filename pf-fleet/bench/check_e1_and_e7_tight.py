import json, sys, numpy as np, pandas as pd
sys.path.append("pf-fleet/fleet")
sys.path.append("pf-fleet/stats")
sys.path.append("pf-fleet/scheduler")
from fleet_generator import generate_fleet
from fleet_scheduler import FleetScheduler, SchedulerConfig

print("=== E1 DISAGREEING COMPONENTS ===")
cpu = json.load(open("pf-fleet/cpu/live_e1_cpu.json"))["results"]
gpu = json.load(open("pf-fleet/gpu/live_e1_gpu.json"))["results"]
fleet100 = json.load(open("pf-fleet/fleet/fleet_100.json"))["components"]
for c, g, meta in zip(cpu, gpu, fleet100):
    dc = 1 if c["P_hat"] > 0.05 else 0
    dg = 1 if g["P_hat"] > 0.05 else 0
    if dc != dg:
        print(f"ID {c['id']} ({meta['family_name']}, true_rul={meta['true_rul']}, tau={meta['tau_i']}): "
              f"CPU P_hat={c['P_hat']:.4f} (dec={dc}), GPU P_hat={g['P_hat']:.4f} (dec={dg}), "
              f"CPU med_rul={c['median_rul']}, GPU med_rul={g['median_rul']}")

print("\n=== E7 TIGHT DEADLINE (M=1000, T=0.5s, 5 seeds) ===")
seeds = [42, 43, 44, 45, 46]
fleets = {s: generate_fleet(fleet_size=1000, fraction_near_boundary=0.30, seed=s)["components"] for s in seeds}
for pol in ["S0", "S1", "S2", "S3", "S4"]:
    misses, errs, stales, nus = [], [], [], []
    for s in seeds:
        np.random.seed(s)
        sc = FleetScheduler(fleets[s], SchedulerConfig(T_interval=0.5, num_intervals=15))
        res = sc.run_simulation(policy=pol)
        misses.append(res["deadline_miss_rate"] * 100)
        errs.append(res["mean_decision_error"] * 100)
        stales.append(res["mean_staleness"])
        nus.append(res["mean_allocated_nu"])
    print(f"{pol}: Miss={np.mean(misses):.1f}%, Err={np.mean(errs):.2f}%+/-{np.std(errs, ddof=1):.2f}%, Stale={np.mean(stales):.2f}, Nu={np.mean(nus):.2f}")
