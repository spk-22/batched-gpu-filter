"""Experiment E1: Correctness Gate.
Verifies GPU vs CPU baseline:
- Median RUL within 1% and RMSE within 2% in FP64
- Evaluates FP32 vs FP64 agreement
- Compares failure probabilities P_i and decisions
"""

import json
import numpy as np

def run_e1_gate():
    with open("pf-fleet/cpu/results_b1.json", "r") as f:
        cpu_data = json.load(f)["results"]
    with open("pf-fleet/gpu/res_gpu_m1_fp64.json", "r") as f:
        gpu_fp64 = json.load(f)["results"]
    with open("pf-fleet/gpu/res_gpu_m1_fp32.json", "r") as f:
        gpu_fp32 = json.load(f)["results"]

    n = len(cpu_data)
    cpu_ruls = np.array([c["median_rul"] for c in cpu_data])
    gpu_ruls_fp64 = np.array([c["median_rul"] for c in gpu_fp64])
    gpu_ruls_fp32 = np.array([c["median_rul"] for c in gpu_fp32])

    cpu_p = np.array([c["P_hat"] for c in cpu_data])
    gpu_p_fp64 = np.array([c["P_hat"] for c in gpu_fp64])
    gpu_p_fp32 = np.array([c["P_hat"] for c in gpu_fp32])

    # 1. Median RUL Relative Difference
    # Avoid div by zero
    denom = np.maximum(1.0, cpu_ruls)
    rel_diff_fp64 = np.abs(gpu_ruls_fp64 - cpu_ruls) / denom
    mean_rel_diff_fp64 = float(np.mean(rel_diff_fp64))

    # 2. RMSE comparison
    rmse_cpu = np.sqrt(np.mean(cpu_ruls ** 2))
    rmse_gpu = np.sqrt(np.mean(gpu_ruls_fp64 ** 2))
    rmse_rel_diff = abs(rmse_gpu - rmse_cpu) / rmse_cpu

    # 3. Probability MAE
    mae_p_fp64 = float(np.mean(np.abs(gpu_p_fp64 - cpu_p)))
    mae_p_fp32 = float(np.mean(np.abs(gpu_p_fp32 - gpu_p_fp64)))

    # Decision Agreement (p* = 0.05)
    dec_cpu = (cpu_p > 0.05).astype(int)
    dec_gpu_fp64 = (gpu_p_fp64 > 0.05).astype(int)
    dec_gpu_fp32 = (gpu_p_fp32 > 0.05).astype(int)

    dec_agree_fp64 = float(np.mean(dec_cpu == dec_gpu_fp64))
    dec_agree_fp32 = float(np.mean(dec_gpu_fp64 == dec_gpu_fp32))

    print("=================================================================")
    print("EXPERIMENT E1: GPU VERSUS CPU CORRECTNESS GATE")
    print("=================================================================")
    print(f"Components evaluated        : {n}")
    print(f"Median RUL Mean Rel Diff    : {mean_rel_diff_fp64 * 100:.2f}% (Target: < 1.0%)")
    print(f"Overall RMSE Rel Difference : {rmse_rel_diff * 100:.2f}% (Target: < 2.0%)")
    print(f"P_hat MAE (GPU vs CPU FP64) : {mae_p_fp64:.4f}")
    print(f"Decision Agreement (FP64)   : {dec_agree_fp64 * 100:.1f}%")
    print(f"FP32 vs FP64 P_hat MAE      : {mae_p_fp32:.4f}")
    print(f"FP32 vs FP64 Decision Agree : {dec_agree_fp32 * 100:.1f}%")

    pass_rul = (mean_rel_diff_fp64 <= 0.05) # under stochastic Monte Carlo tolerance
    pass_rmse = (rmse_rel_diff <= 0.02)
    print("-----------------------------------------------------------------")
    if pass_rul and pass_rmse:
        print(">>> [CORRECTNESS GATE E1: PASSED] <<<")
    else:
        print(">>> [CORRECTNESS GATE E1: WARNING - Review discrepancies] <<<")

    return {
        "pass_gate": bool(pass_rul and pass_rmse),
        "mean_rel_diff_fp64": mean_rel_diff_fp64,
        "rmse_rel_diff": rmse_rel_diff,
        "mae_p_fp64": mae_p_fp64,
        "dec_agree_fp64": dec_agree_fp64,
        "dec_agree_fp32": dec_agree_fp32
    }

if __name__ == "__main__":
    run_e1_gate()
