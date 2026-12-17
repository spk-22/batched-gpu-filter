"""All-Core CPU vs 1-Thread CPU vs Tesla T4 GPU Benchmark (E3) & True FP32 vs FP64 Check (E10)."""

import os
import json
import csv
import time
import subprocess
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
CPU_EXE = os.path.join(BASE_DIR, "cpu", "pf_cpu.exe")
GPU_EXE = os.path.join(BASE_DIR, "gpu", "gpu_engine.exe")
BENCH_DIR = os.path.join(BASE_DIR, "bench")


def run_allcore_cpu_vs_gpu():
    print("\n=== All-Core CPU (8 threads) vs 1-Thread CPU vs Tesla T4 GPU ===")
    # Load T4 GPU benchmarks from cuda_benchmarks_new_2.csv
    t4_times = {}
    t4_csv = os.path.join(ROOT_DIR, "cuda_benchmarks_new_2.csv")
    if os.path.exists(t4_csv):
        with open(t4_csv) as f:
            for r in csv.DictReader(f):
                if r.get("mapping") == "M2" and r.get("batching") == "G1" and r.get("precision") == "FP64":
                    M = int(r["fleet_size"])
                    t4_times.setdefault(M, []).append(float(r["total_sec"]))

    fleets = [
        (100, os.path.join(BASE_DIR, "fleet", "fleet_100.json")),
        (300, os.path.join(BASE_DIR, "fleet", "fleet_300.json")),
        (1000, os.path.join(BASE_DIR, "fleet", "fleet_1000.json")),
    ]
    rows = []
    tmp_out = os.path.join(BASE_DIR, "cpu", "tmp_cpu_bench.json")

    for M, fpath in fleets:
        if not os.path.exists(fpath):
            continue
        t_1c = None
        if M <= 300:
            t0 = time.perf_counter()
            subprocess.run([CPU_EXE, "--fleet", fpath, "--Nx", "300", "--Nu", "20", "--threads", "1", "--output", tmp_out],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_1c = time.perf_counter() - t0
        else:
            # Extrapolate 1-core from M=300 linear scaling only if skipped, or run directly (M=1000 1-core takes ~14s)
            t0 = time.perf_counter()
            subprocess.run([CPU_EXE, "--fleet", fpath, "--Nx", "300", "--Nu", "20", "--threads", "1", "--output", tmp_out],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_1c = time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run([CPU_EXE, "--fleet", fpath, "--Nx", "300", "--Nu", "20", "--threads", "8", "--output", tmp_out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t_8c = time.perf_counter() - t0

        t_t4 = float(np.median(t4_times[M])) if M in t4_times else np.nan
        sp_vs_1c = (t_1c / t_t4) if not np.isnan(t_t4) and t_t4 > 0 else np.nan
        sp_vs_8c = (t_8c / t_t4) if not np.isnan(t_t4) and t_t4 > 0 else np.nan
        rows.append({
            "Fleet_M": M,
            "CPU_1Core_s": round(t_1c, 4),
            "CPU_8Core_s": round(t_8c, 4),
            "OMP_Speedup": round(t_1c / t_8c, 2),
            "T4_GPU_s": round(t_t4, 4) if not np.isnan(t_t4) else "N/A",
            "GPU_vs_1Core": round(sp_vs_1c, 2) if not np.isnan(sp_vs_1c) else "N/A",
            "GPU_vs_8Core_AllCore": round(sp_vs_8c, 2) if not np.isnan(sp_vs_8c) else "N/A",
        })
        print(f"  M={M:4d}: 1-Core={t_1c:6.3f}s, 8-Core={t_8c:6.3f}s ({t_1c/t_8c:.1f}x OMP), T4={t_t4:.4f}s -> GPU vs 8-Core={sp_vs_8c:.1f}x")

    if os.path.exists(tmp_out):
        os.remove(tmp_out)

    out_csv = os.path.join(BENCH_DIR, "e3_allcore_cpu_vs_gpu.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved all-core CPU comparison to {out_csv}")


def run_true_fp32_check():
    print("\n=== True FP32 vs FP64 Verification (fleet_100.json, Nx=300, Nu=20) ===")
    fpath = os.path.join(BASE_DIR, "fleet", "fleet_100.json")
    out64 = os.path.join(BASE_DIR, "gpu", "tmp_fp64.json")
    out32 = os.path.join(BASE_DIR, "gpu", "tmp_fp32.json")
    tmp_csv = os.path.join(BENCH_DIR, "tmp_fp_check.csv")

    subprocess.run([GPU_EXE, "--fleet", fpath, "--Nx", "300", "--Nu", "20", "--mapping", "M2", "--threads", "8", "--output", out64, "--csv", tmp_csv],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([GPU_EXE, "--fleet", fpath, "--Nx", "300", "--Nu", "20", "--mapping", "M2", "--threads", "8", "--fp32", "--output", out32, "--csv", tmp_csv],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    with open(out64) as f:
        d64 = json.load(f)
    with open(out32) as f:
        d32 = json.load(f)

    r64, r32 = d64["results"], d32["results"]
    p64 = np.array([r["P_hat"] for r in r64])
    p32 = np.array([r["P_hat"] for r in r32])
    m64 = np.array([r["median_rul"] for r in r64])
    m32 = np.array([r["median_rul"] for r in r32])
    dec64 = np.array([r["decision"] for r in r64])
    dec32 = np.array([r["decision"] for r in r32])

    dec_agree = float(np.mean(dec64 == dec32)) * 100.0
    mae_p = float(np.mean(np.abs(p64 - p32)))
    med_rel_diff = float(np.mean(np.abs(m64 - m32) / np.maximum(1.0, m64))) * 100.0
    print(f"  Precision tag: {d32['precision']}")
    print(f"  Decision Agreement (True FP32 vs FP64): {dec_agree:.1f}%")
    print(f"  P_hat MAE: {mae_p:.5f}, Median RUL Mean Rel Diff: {med_rel_diff:.2f}%")

    for tmp in (out64, out32, tmp_csv):
        if os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    run_allcore_cpu_vs_gpu()
    run_true_fp32_check()
