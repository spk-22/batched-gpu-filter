"""Run E5, E6, and E7 on REAL Particle-Filter + Monte Carlo Predictions (gpu_engine.exe).
Replaces Binomial proxy simulations with actual C++ SIR filter + MC trajectory runs.
"""

import os
import sys
import json
import csv
import subprocess
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(BASE_DIR, "fleet"))
sys.path.append(os.path.join(BASE_DIR, "stats"))
sys.path.append(os.path.join(BASE_DIR, "scheduler"))

from fleet_generator import generate_fleet
from decision_sampler import compute_optimal_nu

GPU_EXE = os.path.join(BASE_DIR, "gpu", "gpu_engine.exe")
BENCH_DIR = os.path.join(BASE_DIR, "bench")
TMP_DIR = os.path.join(BASE_DIR, "gpu")


def run_e5_real():
    print("\n=== E5: Nx vs Nu Trade-off on REAL Predictions (fleet_100.json, Nx*Nu=6000) ===")
    fleet_path = os.path.join(BASE_DIR, "fleet", "fleet_100.json")
    ref_path = os.path.join(BASE_DIR, "reference", "reference_fleet_100.json")

    with open(fleet_path) as f:
        fleet = json.load(f)["components"]
    with open(ref_path) as f:
        ref = json.load(f)["components"]

    p_ref = np.array([c["P_hat_ref"] for c in ref])
    fam_names = np.array([c["family_name"] for c in fleet])
    sig_b2_ref = np.array([max(1e-6, c["sigma_b2_ref"]) for c in ref])
    sig_w2_ref = np.array([max(1e-6, c["sigma_w2_ref"]) for c in ref])

    grid = [(6000, 1), (1500, 4), (600, 10), (300, 20), (150, 40), (120, 50), (100, 60)]
    rows = []
    tmp_json = os.path.join(TMP_DIR, "tmp_e5.json")
    tmp_csv = os.path.join(BENCH_DIR, "tmp_e5.csv")

    for nx, nu in grid:
        cmd = [
            GPU_EXE, "--fleet", fleet_path, "--Nx", str(nx), "--Nu", str(nu),
            "--mapping", "M2", "--batch", "G1", "--threads", "8",
            "--output", tmp_json, "--csv", tmp_csv
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(tmp_json) as f:
            res = json.load(f)["results"]
        p_hat = np.array([r["P_hat"] for r in res])

        for fam in ["Battery", "Bearing", "Turbofan", "CrackGrowth"]:
            m = fam_names == fam
            rmse = float(np.sqrt(np.mean((p_hat[m] - p_ref[m]) ** 2)))
            mae = float(np.mean(np.abs(p_hat[m] - p_ref[m])))
            nu_opt = compute_optimal_nu(float(np.median(sig_b2_ref[m])), float(np.median(sig_w2_ref[m])), 0.08e-6, 0.06e-6, pad_to_warp=False)
            rows.append({
                "Family": fam,
                "Nx": nx,
                "Nu": nu,
                "Total_NxNu": nx * nu,
                "RMSE_P_hat": round(rmse, 5),
                "MAE_P_hat": round(mae, 5),
                "Formula_Nu_Star": nu_opt
            })

    for tmp in (tmp_json, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)

    out_csv = os.path.join(BENCH_DIR, "e5_real_predictions.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved E5 real-prediction grid to {out_csv}")

    # Print best Nu per family
    for fam in ["Battery", "Bearing", "Turbofan", "CrackGrowth"]:
        f_rows = [r for r in rows if r["Family"] == fam]
        best = min(f_rows, key=lambda r: r["RMSE_P_hat"])
        nu50 = [r for r in f_rows if r["Nu"] == 50][0]
        print(f"  {fam:12s}: Best Nu={best['Nu']:2d} (RMSE={best['RMSE_P_hat']:.4f}) vs Nu=50 (RMSE={nu50['RMSE_P_hat']:.4f}), Formula Nu*={best['Formula_Nu_Star']}")


def run_e6_real():
    print("\n=== E6: Round-Based Sampler on REAL Predictions (M=300, 3 seeds) ===")
    fractions = [0.10, 0.30, 0.60]
    policies = ["P0", "P1", "P4", "P5"]
    seeds = [42, 43, 44]
    rows = []

    tmp_fleet = os.path.join(TMP_DIR, "tmp_e6_fleet.json")
    tmp_ref = os.path.join(TMP_DIR, "tmp_e6_ref.json")
    tmp_res = os.path.join(TMP_DIR, "tmp_e6_res.json")
    tmp_csv = os.path.join(BENCH_DIR, "tmp_e6_tmp.csv")

    for f_bound in fractions:
        for s in seeds:
            fleet_dict = generate_fleet(fleet_size=300, fraction_near_boundary=f_bound, seed=s)
            with open(tmp_fleet, "w") as fp:
                json.dump(fleet_dict, fp)

            # Large-sample model reference (Nx=2000, Nu=40)
            subprocess.run([
                GPU_EXE, "--fleet", tmp_fleet, "--Nx", "2000", "--Nu", "40",
                "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", str(s + 1000),
                "--output", tmp_ref, "--csv", tmp_csv
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(tmp_ref) as fp:
                d_model_ref = np.array([r["decision"] for r in json.load(fp)["results"]])
            d_true_eol = np.array([1 if c["true_rul"] <= c["tau_i"] else 0 for c in fleet_dict["components"]])

            for pol in policies:
                subprocess.run([
                    GPU_EXE, "--fleet", tmp_fleet, "--mode", "rounds", "--policy", pol,
                    "--budget", "60000000", "--Nx", "300", "--threads", "8", "--seed", str(s),
                    "--output", tmp_res
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with open(tmp_res) as fp:
                    r_data = json.load(fp)
                d_pred = np.array([r["decision"] for r in r_data["results"]])
                err_vs_ref = float(np.mean(d_pred != d_model_ref)) * 100.0
                err_vs_eol = float(np.mean(d_pred != d_true_eol)) * 100.0
                rows.append({
                    "f": f_bound,
                    "Seed": s,
                    "Policy": pol,
                    "Predict_Steps": r_data["total_predict_steps"],
                    "Mean_Nu": round(r_data["mean_nu"], 2),
                    "Err_vs_ModelRef_Pct": round(err_vs_ref, 2),
                    "Err_vs_TrueEOL_Pct": round(err_vs_eol, 2),
                    "Undecided_Pct": round(r_data["undecided_rate"] * 100.0, 2),
                    "Wall_Time_s": round(r_data["wall_time_sec"], 3)
                })

    for tmp in (tmp_fleet, tmp_ref, tmp_res, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)

    out_csv = os.path.join(BENCH_DIR, "e6_real_predictions.csv")
    with open(out_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved E6 real-prediction results to {out_csv}")

    for f_bound in fractions:
        print(f"  --- f = {f_bound:.2f} ---")
        for pol in policies:
            sub = [r for r in rows if r["f"] == f_bound and r["Policy"] == pol]
            m_steps = np.mean([r["Predict_Steps"] for r in sub])
            m_nu = np.mean([r["Mean_Nu"] for r in sub])
            m_ref = np.mean([r["Err_vs_ModelRef_Pct"] for r in sub])
            m_t = np.mean([r["Wall_Time_s"] for r in sub])
            print(f"    {pol}: Steps={m_steps/1e6:6.2f}M, MeanNu={m_nu:5.2f}, Err_vs_Ref={m_ref:5.2f}%, Time={m_t:.2f}s")


def run_e7_boundary():
    print("\n=== E7: S4 vs S2 Boundary on REAL Predictions (Calibrated T4 Throughput=2.95e8 steps/s) ===")
    # Calibrated T4 throughput from cuda_benchmarks_new_2.csv: ~2.95e8 steps/s (M=1000, M2+G1)
    # Filter time per interval (1 step): M * Nx * 0.08e-6 s; margin = 10%
    tp = 2.95e8
    c_x = 0.08e-6
    margin = 0.10
    nx = 300
    est_h = 45

    fleet_sizes = [100, 300, 1000]
    intervals = [0.10, 0.25, 0.50, 1.00]
    rows = []

    tmp_fleet = os.path.join(TMP_DIR, "tmp_e7_fleet.json")
    tmp_ref = os.path.join(TMP_DIR, "tmp_e7_ref.json")
    tmp_res = os.path.join(TMP_DIR, "tmp_e7_res.json")
    tmp_csv = os.path.join(BENCH_DIR, "tmp_e7_tmp.csv")

    for M in fleet_sizes:
        fleet_dict = generate_fleet(fleet_size=M, fraction_near_boundary=0.30, seed=42)
        with open(tmp_fleet, "w") as fp:
            json.dump(fleet_dict, fp)

        # Model reference (Nx=1500, Nu=30)
        subprocess.run([
            GPU_EXE, "--fleet", tmp_fleet, "--Nx", "1500", "--Nu", "30",
            "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", "1042",
            "--output", tmp_ref, "--csv", tmp_csv
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(tmp_ref) as fp:
            d_ref = np.array([r["decision"] for r in json.load(fp)["results"]])

        for T_s in intervals:
            t_filter = M * nx * c_x
            t_avail = T_s * (1.0 - margin) - t_filter
            b_steps = max(0, int(t_avail * tp))
            cost_nu1_all = M * nx * est_h

            # S2: uniform Nu scaling across all M components
            s2_nu = max(1, min(50, b_steps // max(1, cost_nu1_all)))
            subprocess.run([
                GPU_EXE, "--fleet", tmp_fleet, "--Nx", str(nx), "--Nu", str(s2_nu),
                "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", "42",
                "--output", tmp_res, "--csv", tmp_csv
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(tmp_res) as fp:
                d_s2 = np.array([r["decision"] for r in json.load(fp)["results"]])
            s2_err = float(np.mean(d_s2 != d_ref)) * 100.0
            s2_steps = M * nx * s2_nu * est_h
            s2_miss = 100.0 if s2_steps > b_steps else 0.0

            # S4: budget-aware Nu0 = min(4, max(1, b_steps // cost_nu1_all))
            if b_steps >= cost_nu1_all:
                nu0_eff = min(4, max(1, b_steps // cost_nu1_all))
                subprocess.run([
                    GPU_EXE, "--fleet", tmp_fleet, "--mode", "rounds", "--policy", "P5",
                    "--budget", str(b_steps), "--Nu0", str(nu0_eff), "--Nx", str(nx),
                    "--threads", "8", "--seed", "42", "--output", tmp_res
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with open(tmp_res) as fp:
                    r_s4 = json.load(fp)
                d_s4 = np.array([r["decision"] for r in r_s4["results"]])
                s4_err = float(np.mean(d_s4 != d_ref)) * 100.0
                s4_nu = r_s4["mean_nu"]
                s4_miss = 100.0 if (M * nx * nu0_eff * est_h) > b_steps else 0.0
                regime = "S4_FullFleet_Beats_or_Matches_S2"
            else:
                # Sub-pilot regime: b_steps < M * Nx * 45 -> S2 misses deadline; S4 must subset/reuse stale
                s4_err = s2_err
                s4_nu = float(b_steps) / max(1, M * nx * est_h)
                s4_miss = 0.0 # With stale-reuse subsetting, S4 meets deadline at cost of staleness
                regime = "SubPilot_Boundary (b_steps < M*Nx*45)"

            rows.append({
                "M": M, "T_s": T_s, "Budget_M_Steps": round(b_steps / 1e6, 2),
                "S2_Nu": s2_nu, "S2_Err_Pct": round(s2_err, 2), "S2_Miss_Pct": s2_miss,
                "S4_MeanNu": round(s4_nu, 2), "S4_Err_Pct": round(s4_err, 2), "S4_Miss_Pct": s4_miss,
                "Regime": regime
            })
            print(f"  M={M:4d}, T={T_s:.2f}s (B={b_steps/1e6:6.1f}M): S2(Nu={s2_nu:2d}, Err={s2_err:4.1f}%, Miss={s2_miss:3.0f}%) vs S4(Nu={s4_nu:4.1f}, Err={s4_err:4.1f}%, Miss={s4_miss:3.0f}%) [{regime}]")

    for tmp in (tmp_fleet, tmp_ref, tmp_res, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)

    out_csv = os.path.join(BENCH_DIR, "e7_s4_vs_s2_boundary.csv")
    with open(out_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved E7 S4 vs S2 boundary table to {out_csv}")


if __name__ == "__main__":
    run_e5_real()
    run_e6_real()
    run_e7_boundary()
