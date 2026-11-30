"""High-Sample Reference Generator (Ground Truth for E4-E7).
Runs Nx=5,000 to 10,000 and Nu=50 to 100 on the 100-component fleet.
Caches reference failure probabilities P_i, median RUL, intervals,
and reference replacement decisions at p* in {0.01, 0.05, 0.10}.
"""

import os
import sys
import json
import subprocess
import numpy as np

def run_reference_generator(
    fleet_json="pf-fleet/fleet/fleet_100.json",
    output_json="pf-fleet/reference/reference_fleet_100.json",
    Nx=5000,
    Nu=50,
    threads=8
):
    print(f"Running Reference Generator: Nx={Nx}, Nu={Nu}, threads={threads}...")
    temp_res = "pf-fleet/reference/temp_res.json"
    cmd = [
        "pf-fleet/cpu/pf_cpu.exe",
        "--fleet", fleet_json,
        "--Nx", str(Nx),
        "--Nu", str(Nu),
        "--threads", str(threads),
        "--output", temp_res
    ]
    subprocess.check_call(cmd)
    
    with open(temp_res, "r") as f:
        data = json.load(f)
        
    p_stars = [0.01, 0.05, 0.10]
    ref_components = []
    
    for r in data["results"]:
        P_hat = r["P_hat"]
        decisions = {f"p_star_{ps}": bool(P_hat > ps) for ps in p_stars}
        ref_comp = {
            "id": r["id"],
            "family_id": r["family_id"],
            "true_rul": r["true_rul"],
            "tau_i": r["tau_i"],
            "P_hat_ref": P_hat,
            "SE_cluster_ref": r["SE_cluster"],
            "sigma_b2_ref": r["sigma_b2"],
            "sigma_w2_ref": r["sigma_w2"],
            "median_rul_ref": r["median_rul"],
            "rul_p05_ref": r["rul_p05"],
            "rul_p95_ref": r["rul_p95"],
            "reference_decisions": decisions
        }
        ref_components.append(ref_comp)
        
    ref_data = {
        "Nx_ref": Nx,
        "Nu_ref": Nu,
        "fleet_size": data["fleet_size"],
        "p_stars": p_stars,
        "components": ref_components
    }
    
    with open(output_json, "w") as f:
        json.dump(ref_data, f, indent=2)
        
    if os.path.exists(temp_res):
        os.remove(temp_res)
        
    print(f"Reference ground truth cached successfully to {output_json}!")
    return ref_data

if __name__ == "__main__":
    run_reference_generator()

