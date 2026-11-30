"""Pilot Benchmark Runner for CPU Baselines (B0 Sequential and B1 OpenMP).
Measures particle-steps per second, c_x (filter cost per particle per step),
and c_u (prediction trajectory cost per step) across fleet sizes and particle counts.
Saves results to pf-fleet/bench/pilot_cpu.csv.
"""

import os
import subprocess
import pandas as pd

def run_pilot():
    fleet_100 = "pf-fleet/fleet/fleet_100.json"
    pilot_csv = "pf-fleet/bench/pilot_cpu.csv"
    
    # Clean previous CSV to ensure a fresh, structured benchmark log
    if os.path.exists(pilot_csv):
        os.remove(pilot_csv)

    configs = [
        # Variant, Nx, Nu, threads
        ("B0_Sequential", 100, 10, 1),
        ("B0_Sequential", 300, 20, 1),
        ("B0_Sequential", 1000, 20, 1),
        ("B1_OpenMP_2T", 300, 20, 2),
        ("B1_OpenMP_4T", 300, 20, 4),
        ("B1_OpenMP_8T", 300, 20, 8),
        ("B1_OpenMP_8T", 1000, 50, 8),
    ]

    print("=================================================================")
    print("Running CPU Baseline Pilot Benchmark (B0 vs B1 OpenMP Scaling)...")
    print("=================================================================")

    for name, nx, nu, th in configs:
        cmd = [
            "pf-fleet/cpu/pf_cpu.exe",
            "--fleet", fleet_100,
            "--Nx", str(nx),
            "--Nu", str(nu),
            "--threads", str(th),
            "--output", f"pf-fleet/cpu/res_{name}_Nx{nx}_Nu{nu}.json",
            "--pilot_csv", pilot_csv
        ]
        print(f"--> Running {name}: Nx={nx}, Nu={nu}, threads={th}...")
        subprocess.check_call(cmd)

    print("\nBenchmark completed. Reading pilot_cpu.csv:")
    df = pd.read_csv(pilot_csv)
    print(df.to_string())

if __name__ == "__main__":
    run_pilot()

