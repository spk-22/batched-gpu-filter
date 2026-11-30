"""Fleet Size Scaling Benchmark (M = 100, 300, 1000, 3000, 10000).
Measures B0 and B1 scaling across the full fleet size range.
Appends all measurements to pf-fleet/bench/pilot_cpu.csv.
"""

import os
import subprocess
import pandas as pd

def run_fleet_scaling():
    sizes = [100, 300, 1000, 3000, 10000]
    pilot_csv = "pf-fleet/bench/pilot_cpu.csv"

    print("==========================================================================")
    print("Benchmarking Fleet Scaling on CPU Baseline (B1 OpenMP 8-Threads, Nx=300, Nu=20)")
    print("==========================================================================")

    for m in sizes:
        fleet_file = f"pf-fleet/fleet/fleet_{m}.json"
        out_json = f"pf-fleet/cpu/res_fleet_{m}.json"
        cmd = [
            "pf-fleet/cpu/pf_cpu.exe",
            "--fleet", fleet_file,
            "--Nx", "300",
            "--Nu", "20",
            "--threads", "8",
            "--output", out_json,
            "--pilot_csv", pilot_csv
        ]
        print(f"--> Running Fleet Size M = {m} on 8 OpenMP threads...")
        subprocess.check_call(cmd)

    print("\nFleet scaling benchmark complete! Updated pilot_cpu.csv:")
    df = pd.read_csv(pilot_csv)
    print(df.to_string())

if __name__ == "__main__":
    run_fleet_scaling()

