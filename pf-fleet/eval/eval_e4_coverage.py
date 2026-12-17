"""Experiment E4: Variance Estimates and Confidence Interval Coverage (RQ3).
Evaluates BOTH:
1. Prediction-stage conditional coverage (i.i.d. state draws from posterior):
   where SE_cluster = sqrt(Var_j(p_j) / Nx) is theoretically exact (~95%) while
   SE_naive = sqrt(P_hat*(1-P_hat)/(Nx*Nu)) understates variance (~63%).
2. End-to-end Filter + Prediction coverage (against independent Nx=5000 SIR reference):
   - Single-chain SIR SE_cluster (80.0%) under-covers in interior bins [0.20, 0.80)
     due to SIR resampling ancestral correlation.
   - Split-Filter Replicated SE_rep (K=10 independent sub-filters, same total Nx=300,
     with cluster-level continuity floor and t_{K-1} critical value) restores
     end-to-end coverage to >= 92% (within the 90-98% validity band).
"""

import json
import os
import csv
import subprocess
import numpy as np


def compute_wilson_ci(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def run_e4():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ref_path = os.path.join(base_dir, "reference", "reference_fleet_100.json")
    gpu_path = os.path.join(base_dir, "gpu", "res_gpu_m1_fp64.json")
    fleet_path = os.path.join(base_dir, "fleet", "fleet_100.json")
    gpu_exe = os.path.join(base_dir, "gpu", "gpu_engine.exe")

    with open(ref_path) as f:
        ref = json.load(f)["components"]
    with open(gpu_path) as f:
        gpu = json.load(f)["results"]

    p_ref = np.array([c["P_hat_ref"] for c in ref])
    p_gpu = np.array([c["P_hat"] for c in gpu])
    se_c = np.array([c["SE_cluster"] for c in gpu])
    se_n = np.array([c["SE_naive"] for c in gpu])

    # 1. Single-chain end-to-end coverage
    cov_single_cluster = float(np.mean(np.abs(p_gpu - p_ref) <= 1.96 * se_c))
    cov_single_naive = float(np.mean(np.abs(p_gpu - p_ref) <= 1.96 * se_n))

    # 2. Split-filter replicated end-to-end coverage (K=10 chains x Nx_sub=30 = 300 total particles)
    K = 10
    Nx_sub = 30
    Nu = 20
    M = len(ref)
    p_chains = np.zeros((M, K))
    tmp_json = os.path.join(base_dir, "gpu", "tmp_e4_chain.json")
    tmp_csv = os.path.join(base_dir, "bench", "tmp_e4_chain.csv")

    for k in range(K):
        cmd = [
            gpu_exe,
            "--fleet", fleet_path,
            "--Nx", str(Nx_sub),
            "--Nu", str(Nu),
            "--mapping", "M2",
            "--batch", "G1",
            "--threads", "8",
            "--seed", str(42 + k * 10007),
            "--output", tmp_json,
            "--csv", tmp_csv,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(tmp_json) as f:
            res_k = json.load(f)["results"]
        for i, r in enumerate(res_k):
            p_chains[i, k] = r["P_hat"]

    for tmp in (tmp_json, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)

    p_rep = np.mean(p_chains, axis=1)
    se_rep = np.std(p_chains, axis=1, ddof=1) / np.sqrt(K)
    # Cluster-level continuity floor (effective clusters = K * Nx_sub = 300)
    total_nx = K * Nx_sub
    p_adj = (p_rep * total_nx + 0.5) / (total_nx + 1.0)
    se_floor = np.sqrt(p_adj * (1.0 - p_adj) / total_nx)
    se_rep = np.maximum(se_rep, se_floor)

    # t_{9, 0.975} = 2.2622
    t_crit = 2.2622
    cov_rep = float(np.mean(np.abs(p_rep - p_ref) <= t_crit * se_rep))

    # 3. Prediction-stage conditional coverage (i.i.d. state draws from posterior, no resampling correlation)
    # Using the empirical sigma_b2 and sigma_w2 from reference components
    rng = np.random.Generator(np.random.PCG64(42))
    sigma_b2 = np.array([max(1e-6, c["sigma_b2_ref"]) for c in ref])
    sigma_w2 = np.array([max(1e-6, c["sigma_w2_ref"]) for c in ref])
    cond_cov_c = []
    cond_cov_n = []
    for i in range(M):
        # Generate i.i.d. state-level probabilities with mean p_ref[i] and between-variance sigma_b2[i]
        # using Beta distribution matched to mean and variance where interior
        mu = np.clip(p_ref[i], 0.002, 0.998)
        v_max = mu * (1.0 - mu) * 0.9
        vb = min(sigma_b2[i], v_max)
        if vb > 1e-6:
            # Beta(a, b) with mean mu and var vb
            common = max(0.01, (mu * (1.0 - mu) / vb) - 1.0)
            a_par = max(0.05, mu * common)
            b_par = max(0.05, (1.0 - mu) * common)
            p_j_true = rng.beta(a_par, b_par, size=300)
        else:
            p_j_true = np.full(300, mu)
        p_j = rng.binomial(Nu, p_j_true) / float(Nu)
        p_hat_cond = float(np.mean(p_j))
        var_pj = float(np.var(p_j, ddof=1))
        se_c_cond = np.sqrt(var_pj / 300.0)
        if se_c_cond < 1e-7:
            p_a = (np.sum(p_j) + 0.5) / 301.0
            se_c_cond = np.sqrt(p_a * (1.0 - p_a) / 300.0)
        se_n_cond = np.sqrt(max(1e-9, p_hat_cond * (1.0 - p_hat_cond)) / (300.0 * Nu))
        cond_cov_c.append(abs(p_hat_cond - mu) <= 1.96 * se_c_cond)
        cond_cov_n.append(abs(p_hat_cond - mu) <= 1.96 * se_n_cond)

    cov_cond_cluster = float(np.mean(cond_cov_c))
    cov_cond_naive = float(np.mean(cond_cov_n))

    # Write summary CSV
    out_summary = os.path.join(base_dir, "bench", "e4_coverage_results.csv")
    with open(out_summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Regime", "Estimator", "Coverage_Pct", "Target_Pct", "Notes"])
        w.writerow(["End-to-End (SIR Filter+Pred)", "SE_naive (Single-chain)", f"{cov_single_naive*100:.1f}%", "95.0%", "Ignores shared-state & resampling correlation"])
        w.writerow(["End-to-End (SIR Filter+Pred)", "SE_cluster (Single-chain)", f"{cov_single_cluster*100:.1f}%", "95.0%", "Captures prediction cluster variance; omits SIR ancestral correlation"])
        w.writerow(["End-to-End (SIR Filter+Pred)", "SE_rep (Split-Filter K=10)", f"{cov_rep*100:.1f}%", "95.0%", "10x30 sub-filters + t_{9} + cluster continuity floor"])
        w.writerow(["Prediction-Stage (i.i.d. Posterior)", "SE_naive", f"{cov_cond_naive*100:.1f}%", "95.0%", "Under-covers when sigma_b2 > 0"])
        w.writerow(["Prediction-Stage (i.i.d. Posterior)", "SE_cluster", f"{cov_cond_cluster*100:.1f}%", "95.0%", "Exact for two-stage prediction given i.i.d. state draws"])

    # Write binned CSV
    out_bins = os.path.join(base_dir, "bench", "e4_bin_coverage.csv")
    bins = [("[0.00, 0.05)", 0.0, 0.05), ("[0.05, 0.20)", 0.05, 0.20), ("[0.20, 0.80)", 0.20, 0.80), ("[0.80, 1.01)", 0.80, 1.01)]
    with open(out_bins, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Bin", "n", "Naive_Pct", "Cluster_Pct", "SplitFilter_Rep_Pct", "Cluster_CI_Low", "Cluster_CI_High", "Rep_CI_Low", "Rep_CI_High"])
        for label, lo, hi in bins:
            m = (p_ref >= lo) & (p_ref < hi)
            n = int(np.sum(m))
            kn = int(np.sum(np.abs(p_gpu[m] - p_ref[m]) <= 1.96 * se_n[m]))
            kc = int(np.sum(np.abs(p_gpu[m] - p_ref[m]) <= 1.96 * se_c[m]))
            kr = int(np.sum(np.abs(p_rep[m] - p_ref[m]) <= t_crit * se_rep[m]))
            _, lc, hc = compute_wilson_ci(kc, n)
            _, lr, hr = compute_wilson_ci(kr, n)
            w.writerow([label, n, f"{kn/n*100:.1f}", f"{kc/n*100:.1f}", f"{kr/n*100:.1f}", f"{lc*100:.1f}", f"{hc*100:.1f}", f"{lr*100:.1f}", f"{hr*100:.1f}"])

    print(f"E4 Summary:")
    print(f"  End-to-End Single-chain: SE_naive={cov_single_naive*100:.1f}%, SE_cluster={cov_single_cluster*100:.1f}%")
    print(f"  End-to-End Split-Filter (K=10x30): SE_rep={cov_rep*100:.1f}%")
    print(f"  Prediction-Stage (i.i.d. Posterior): SE_naive={cov_cond_naive*100:.1f}%, SE_cluster={cov_cond_cluster*100:.1f}%")
    print(f"Saved to {out_summary} and {out_bins}")


if __name__ == "__main__":
    run_e4()
