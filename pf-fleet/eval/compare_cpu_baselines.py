"""Comparison script for CPU Baselines (B0, B1, B2) against Reference Ground Truth.
Computes RUL accuracy (RMSE, MAE), Decision Error Rate across p* in {0.01, 0.05, 0.10},
and empirical confidence interval coverage.
"""

import json
import numpy as np
import pandas as pd
from metrics import compute_rul_metrics, compute_decision_metrics, compute_coverage

def load_results(path):
    with open(path, "r") as f:
        data = json.load(f)
    return data["results"] if "results" in data else data["components"]

def compare_all():
    print("==========================================================================")
    print("Cross-Validation: B0 (Seq), B1 (OpenMP), B2 (Progpy) vs Reference Ground Truth")
    print("==========================================================================")
    
    ref = load_results("pf-fleet/reference/reference_fleet_100.json")
    b0 = load_results("pf-fleet/cpu/results_b0.json")
    b1 = load_results("pf-fleet/cpu/results_b1.json")
    b2 = load_results("pf-fleet/cpu/results_b2_progpy.json")
    
    # 1. Compare B0 and B1 against Reference on the 100-component fleet
    true_ruls = np.array([c["true_rul"] for c in ref])
    p_ref = np.array([c["P_hat_ref"] for c in ref])
    
    b0_med = np.array([c["median_rul"] for c in b0])
    b0_p = np.array([c["P_hat"] for c in b0])
    b0_se = np.array([c["SE_cluster"] for c in b0])
    b0_se_nv = np.array([c["SE_naive"] for c in b0])
    
    b1_med = np.array([c["median_rul"] for c in b1])
    b1_p = np.array([c["P_hat"] for c in b1])
    b1_se = np.array([c["SE_cluster"] for c in b1])
    b1_se_nv = np.array([c["SE_naive"] for c in b1])

    print("\n--- 1. RUL Accuracy vs True RUL (N=100) ---")
    m_b0 = compute_rul_metrics(b0_med, true_ruls)
    m_b1 = compute_rul_metrics(b1_med, true_ruls)
    print(f"B0 Sequential : RMSE = {m_b0['rmse']:.2f} cycles, MAE = {m_b0['mae']:.2f} cycles, alpha(20%) = {m_b0['alpha_accuracy']*100:.1f}%")
    print(f"B1 OpenMP     : RMSE = {m_b1['rmse']:.2f} cycles, MAE = {m_b1['mae']:.2f} cycles, alpha(20%) = {m_b1['alpha_accuracy']*100:.1f}%")

    print("\n--- 2. Decision Error vs Reference (p* = 0.05, N=100) ---")
    d_b0 = compute_decision_metrics(b0_p, p_ref, p_star=0.05)
    d_b1 = compute_decision_metrics(b1_p, p_ref, p_star=0.05)
    print(f"B0 Decision Error Rate : {d_b0['decision_error_rate']*100:.1f}% (FPR={d_b0['false_positive_rate']*100:.1f}%, FNR={d_b0['false_negative_rate']*100:.1f}%)")
    print(f"B1 Decision Error Rate : {d_b1['decision_error_rate']*100:.1f}% (FPR={d_b1['false_positive_rate']*100:.1f}%, FNR={d_b1['false_negative_rate']*100:.1f}%)")

    print("\n--- 3. Coverage Analysis (Cluster-Robust vs Naive) ---")
    cov_b0_cluster = compute_coverage(b0_p, b0_se, p_ref)
    cov_b0_naive = compute_coverage(b0_p, b0_se_nv, p_ref)
    print(f"B0 Coverage SE_cluster: {cov_b0_cluster*100:.1f}% | SE_naive: {cov_b0_naive*100:.1f}%")
    cov_b1_cluster = compute_coverage(b1_p, b1_se, p_ref)
    cov_b1_naive = compute_coverage(b1_p, b1_se_nv, p_ref)
    print(f"B1 Coverage SE_cluster: {cov_b1_cluster*100:.1f}% | SE_naive: {cov_b1_naive*100:.1f}%")

    # 4. Compare B0, B1, and B2 on first 10 components
    print("\n--- 4. B0 vs B1 vs B2 (Progpy) Cross-Check (First 10 Components) ---")
    b2_ids = [c["id"] for c in b2]
    b0_sub_p = [b0[i]["P_hat"] for i in b2_ids]
    b1_sub_p = [b1[i]["P_hat"] for i in b2_ids]
    b2_sub_p = [c["P_hat"] for c in b2]
    
    b0_sub_med = [b0[i]["median_rul"] for i in b2_ids]
    b1_sub_med = [b1[i]["median_rul"] for i in b2_ids]
    b2_sub_med = [c["median_rul"] for c in b2]
    
    df_compare = pd.DataFrame({
        "Comp_ID": b2_ids,
        "True_RUL": [ref[i]["true_rul"] for i in b2_ids],
        "B0_Med": b0_sub_med,
        "B1_Med": b1_sub_med,
        "B2_Med": b2_sub_med,
        "B0_Phat": b0_sub_p,
        "B1_Phat": b1_sub_p,
        "B2_Phat": b2_sub_p,
    })
    print(df_compare.to_string(index=False))

if __name__ == "__main__":
    compare_all()

