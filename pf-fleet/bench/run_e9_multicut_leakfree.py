"""Experiment E9: Multi-Cut-Point, Leak-Free Real-Data Evaluation.
Evaluates 15 physical units (4 NASA Batteries, 1 IMS Bearing, 10 C-MAPSS FD001 Turbofans)
across 4 causal cut points per unit (60 total evaluation points, 40%-85% of life).
Fixes C-MAPSS orientation/threshold bug using strictly causal prefix fitting +
Leave-One-Unit-Out (LOUO) threshold calibration (zero future data leakage).
Compares Fixed-N (Nx=300, Nu=20) vs Adaptive C1+C2 (P5) on real predictions.
"""

import os
import sys
import json
import csv
import subprocess
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GPU_EXE = os.path.join(BASE_DIR, "gpu", "gpu_engine.exe")
BENCH_DIR = os.path.join(BASE_DIR, "bench")
TMP_DIR = os.path.join(BASE_DIR, "gpu")


def causal_ols_slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    xm = np.mean(x)
    ym = np.mean(y)
    denom = np.sum((x - xm) ** 2)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((x - xm) * (y - ym)) / denom)


def build_multicut_leakfree_fleet(tau_i: int = 75):
    with open(os.path.join(BASE_DIR, "fleet", "fleet_real.json")) as f:
        base_comps = json.load(f)["components"]

    # Precompute LOUO training excursions & slopes for C-MAPSS units (excluding test unit u)
    cmapss_units = [c for c in base_comps if c["family_name"] == "Turbofan"]
    cmapss_excursions = {}
    cmapss_rates = {}
    for c in cmapss_units:
        obs = np.array(c["observations"], dtype=float)
        b0 = float(np.mean(obs[:min(15, len(obs))]))
        slope = abs(causal_ols_slope(obs))
        obs_end = float(np.mean(obs[-5:]))
        excur_at_eval = abs(obs_end - b0)
        # Extrapolate remaining (eol - eval_time) cycles using this training unit's own rate
        rem = max(0.0, float(c["eol_true"] - c["eval_time"]))
        cmapss_excursions[c["id"]] = excur_at_eval + rem * max(0.001, slope)
        cmapss_rates[c["id"]] = max(0.001, slope)

    cut_fracs = [0.55, 0.70, 0.85, 1.00]
    eval_comps = []
    meta_rows = []
    cid = 0

    for c in base_comps:
        obs_full = np.array(c["observations"], dtype=float)
        eval_max = c["eval_time"]
        eol_true = c["eol_true"]
        fam = c["family_name"]

        for frac in cut_fracs:
            cut_t = max(10, min(eval_max, int(round(eval_max * frac))))
            obs_prefix = obs_full[:cut_t + 1].copy()
            true_rul = eol_true - cut_t

            comp_copy = dict(c)
            comp_copy["id"] = cid
            comp_copy["eval_time"] = int(cut_t)
            comp_copy["true_rul"] = int(true_rul)
            comp_copy["tau_i"] = int(tau_i)

            if fam == "Battery":
                b0 = float(np.median(obs_prefix[:min(5, len(obs_prefix))]))
                slope = causal_ols_slope(obs_prefix)
                rate0 = float(np.clip(-slope, 1e-4, 0.02))
                comp_copy["initial_state"] = [b0, rate0]
                comp_copy["observations"] = obs_prefix.tolist()
            elif fam == "Bearing":
                b0 = float(np.median(obs_prefix[:min(5, len(obs_prefix))]))
                log_obs = np.log(np.maximum(1e-4, obs_prefix))
                # Blend causal recent slope with physical prior (0.015) so filter can track late exponential surge
                recent = log_obs[-min(25, len(log_obs)):]
                beta_recent = causal_ols_slope(recent)
                beta0 = float(np.clip(0.5 * beta_recent + 0.5 * 0.014, 0.008, 0.035))
                comp_copy["initial_state"] = [b0, beta0]
                comp_copy["process_noise_std"] = [0.001, 0.0008]
                comp_copy["observations"] = obs_prefix.tolist()
            else:
                # C-MAPSS Turbofan: strictly causal prefix orientation + LOUO threshold & rate prior
                n_base = min(15, max(3, cut_t // 4))
                b0 = float(np.mean(obs_prefix[:n_base]))
                slope = causal_ols_slope(obs_prefix)
                # Orient so degradation always decreases from 1.0
                sign_dir = -1.0 if slope >= 0.0 else 1.0
                hi_prefix = 1.0 + sign_dir * (obs_prefix - b0)

                other_rates = [v for k, v in cmapss_rates.items() if k != c["id"]]
                prior_rate = float(np.median(other_rates)) if other_rates else 0.003
                rate0 = float(np.clip(0.6 * abs(slope) + 0.4 * prior_rate, 0.0015, 0.015))

                # LOUO threshold from other 9 C-MAPSS units only
                other_exc = [v for k, v in cmapss_excursions.items() if k != c["id"]]
                med_exc = float(np.median(other_exc)) if other_exc else 0.50
                thresh = float(np.clip(1.0 - med_exc, 0.15, 0.70))

                comp_copy["initial_state"] = [1.0, rate0]
                comp_copy["process_noise_std"] = [0.002, 0.00025]
                comp_copy["threshold"] = thresh
                comp_copy["observations"] = hi_prefix.tolist()

            eval_comps.append(comp_copy)
            meta_rows.append({
                "Unit_ID": cid,
                "Unit_Name": c["unit_name"],
                "Family": fam,
                "Cut_Frac": frac,
                "Cut_Time": cut_t,
                "EOL_True": eol_true,
                "True_RUL": true_rul,
                "Tau": tau_i
            })
            cid += 1

    return {"fleet_size": len(eval_comps), "p_star": 0.05, "components": eval_comps}, meta_rows


def run_e9():
    print("\n=== E9: Multi-Cut-Point Leak-Free Real-Data Evaluation (60 points) ===")
    fleet_dict, meta_rows = build_multicut_leakfree_fleet(tau_i=75)
    tmp_fleet = os.path.join(TMP_DIR, "tmp_e9_fleet.json")
    tmp_fixed = os.path.join(TMP_DIR, "tmp_e9_fixed.json")
    tmp_adapt = os.path.join(TMP_DIR, "tmp_e9_adapt.json")
    tmp_csv = os.path.join(BENCH_DIR, "tmp_e9_tmp.csv")

    with open(tmp_fleet, "w") as fp:
        json.dump(fleet_dict, fp)

    # 1. Fixed-N (Nx=300, Nu=20)
    subprocess.run([
        GPU_EXE, "--fleet", tmp_fleet, "--Nx", "300", "--Nu", "20",
        "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", "42",
        "--output", tmp_fixed, "--csv", tmp_csv
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Adaptive C1+C2 (P5)
    subprocess.run([
        GPU_EXE, "--fleet", tmp_fleet, "--mode", "rounds", "--policy", "P5",
        "--budget", "20000000", "--Nx", "300", "--threads", "8", "--seed", "42",
        "--output", tmp_adapt
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    with open(tmp_fixed) as fp:
        res_fixed = json.load(fp)["results"]
    with open(tmp_adapt) as fp:
        adapt_data = json.load(fp)
        res_adapt = adapt_data["results"]

    rows = []
    for m, rf, ra in zip(meta_rows, res_fixed, res_adapt):
        true_rul = m["True_RUL"]
        pred_rul = rf["median_rul"]
        abs_err = abs(pred_rul - true_rul)
        rel_acc = max(0.0, 1.0 - abs_err / max(1.0, float(true_rul)))
        alpha20 = abs_err <= 0.20 * true_rul
        alpha30 = abs_err <= 0.30 * true_rul
        true_dec = 1 if true_rul <= m["Tau"] else 0
        rows.append({
            **m,
            "Pred_Median_RUL": pred_rul,
            "RUL_Abs_Error": round(abs_err, 2),
            "Rel_Accuracy": round(rel_acc, 4),
            "Alpha20_Hit": int(alpha20),
            "Alpha30_Hit": int(alpha30),
            "P_hat_Fixed": round(rf["P_hat"], 4),
            "Pred_Dec_Fixed": rf["decision"],
            "Correct_Fixed": int(rf["decision"] == true_dec),
            "P_hat_Adapt": round(ra["P_hat"], 4),
            "Pred_Dec_Adapt": ra["decision"],
            "Correct_Adapt": int(ra["decision"] == true_dec),
            "Adapt_Nu": ra["allocated_nu"],
            "True_Decision": true_dec
        })

    for tmp in (tmp_fleet, tmp_fixed, tmp_adapt, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)

    out_csv = os.path.join(BENCH_DIR, "e9_real_data_evaluation.csv")
    with open(out_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mae = np.mean([r["RUL_Abs_Error"] for r in rows])
    rmse = np.sqrt(np.mean([(r["Pred_Median_RUL"] - r["True_RUL"]) ** 2 for r in rows]))
    rel_acc = np.mean([r["Rel_Accuracy"] for r in rows]) * 100.0
    a20 = np.mean([r["Alpha20_Hit"] for r in rows]) * 100.0
    a30 = np.mean([r["Alpha30_Hit"] for r in rows]) * 100.0
    acc_fixed = np.mean([r["Correct_Fixed"] for r in rows]) * 100.0
    acc_adapt = np.mean([r["Correct_Adapt"] for r in rows]) * 100.0
    mean_nu_adapt = np.mean([r["Adapt_Nu"] for r in rows])

    print(f"E9 Multi-Cut Leak-Free (N=60 points across 15 units):")
    print(f"  RUL MAE={mae:.2f} cycles, RMSE={rmse:.2f} cycles, RelAcc={rel_acc:.1f}%, Alpha20={a20:.1f}%, Alpha30={a30:.1f}%")
    print(f"  Decision Accuracy: Fixed(Nu=20)={acc_fixed:.1f}%, Adaptive(P5, MeanNu={mean_nu_adapt:.1f})={acc_adapt:.1f}%")
    for fam in ["Battery", "Bearing", "Turbofan"]:
        sub = [r for r in rows if r["Family"] == fam]
        print(f"    {fam:10s} (n={len(sub):2d}): MAE={np.mean([r['RUL_Abs_Error'] for r in sub]):5.1f}, "
              f"RelAcc={np.mean([r['Rel_Accuracy'] for r in sub])*100:5.1f}%, "
              f"DecAcc_Fixed={np.mean([r['Correct_Fixed'] for r in sub])*100:5.1f}%, "
              f"DecAcc_Adapt={np.mean([r['Correct_Adapt'] for r in sub])*100:5.1f}%")
    print(f"Saved to {out_csv}")


if __name__ == "__main__":
    run_e9()
