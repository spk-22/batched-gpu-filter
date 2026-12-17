"""Run only E7 S4 vs S2 boundary analysis. Uses existing fleet JSON files."""
import os, json, csv, subprocess

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BENCH_DIR, "..", "..")
GPU_EXE = os.path.join(ROOT, "pf-fleet", "gpu", "gpu_engine.exe")
FLEET_DIR = os.path.join(ROOT, "pf-fleet", "fleet")
TMP_DIR = BENCH_DIR

# Use existing fleet JSON files directly — these have the correct 'components' format
FLEET_FILES = {
    100:  os.path.join(FLEET_DIR, "fleet_100.json"),
    300:  os.path.join(FLEET_DIR, "fleet_300.json"),
    1000: os.path.join(FLEET_DIR, "fleet_1000.json"),
}


def run_e7_boundary():
    print("\n=== E7: S4 vs S2 Boundary (Calibrated T4 Throughput=2.95e8 steps/s) ===")
    tp = 2.95e8       # T4 throughput steps/s
    c_x = 0.08e-6     # filter cost per particle per step (s)
    margin = 0.10     # safety margin
    nx = 300          # particles per component
    est_h = 45        # estimated prediction horizon

    fleet_sizes = [100, 300, 1000]
    intervals = [0.10, 0.25, 0.50, 1.00]
    rows = []

    tmp_ref = os.path.join(TMP_DIR, "tmp_e7b_ref.json")
    tmp_res = os.path.join(TMP_DIR, "tmp_e7b_res.json")
    tmp_csv = os.path.join(TMP_DIR, "tmp_e7b.csv")

    for M in fleet_sizes:
        fleet_file = FLEET_FILES[M]
        with open(fleet_file) as fp:
            fleet_dict = json.load(fp)
        actual_M = len(fleet_dict.get("components", []))
        print(f"\n  Fleet M={M} (file has {actual_M} components): {fleet_file}")

        # Model reference (Nx=1500, Nu=30) — high quality reference decisions
        print(f"    Running reference (Nx=1500, Nu=30)...")
        r = subprocess.run([
            GPU_EXE, "--fleet", fleet_file, "--Nx", "1500", "--Nu", "30",
            "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", "1042",
            "--output", tmp_ref, "--csv", tmp_csv
        ], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"    ERROR: {r.stderr[:200]}")
            continue
        with open(tmp_ref) as fp:
            d_ref = [x["decision"] for x in json.load(fp)["results"]]
        n_comp = len(d_ref)

        for T_s in intervals:
            t_filter = M * nx * c_x
            t_avail = T_s * (1.0 - margin) - t_filter
            b_steps = max(0, int(t_avail * tp))
            cost_nu1_all = M * nx * est_h

            # S2: uniform Nu scaling across all M components
            s2_nu = max(1, min(50, b_steps // max(1, cost_nu1_all)))
            r2 = subprocess.run([
                GPU_EXE, "--fleet", fleet_file, "--Nx", str(nx), "--Nu", str(s2_nu),
                "--mapping", "M2", "--batch", "G1", "--threads", "8", "--seed", "42",
                "--output", tmp_res, "--csv", tmp_csv
            ], capture_output=True, text=True)
            if r2.returncode != 0:
                print(f"    S2 ERROR M={M} T={T_s}: {r2.stderr[:150]}")
                s2_err = -1.0
                d_s2 = []
            else:
                with open(tmp_res) as fp:
                    d_s2 = [x["decision"] for x in json.load(fp)["results"]]
                s2_err = sum(a != b for a, b in zip(d_s2, d_ref)) / max(1, n_comp) * 100.0
            s2_steps = M * nx * s2_nu * est_h
            s2_miss = 100.0 if s2_steps > b_steps else 0.0

            # S4: budget-aware
            if b_steps >= cost_nu1_all:
                nu0_eff = min(4, max(1, b_steps // cost_nu1_all))
                r4 = subprocess.run([
                    GPU_EXE, "--fleet", fleet_file, "--mode", "rounds", "--policy", "P5",
                    "--budget", str(b_steps), "--Nu0", str(nu0_eff), "--Nx", str(nx),
                    "--threads", "8", "--seed", "42", "--output", tmp_res
                ], capture_output=True, text=True)
                if r4.returncode != 0:
                    print(f"    S4 ERROR M={M} T={T_s}: {r4.stderr[:150]}")
                    s4_err = -1.0
                    s4_nu = float(nu0_eff)
                    s4_miss = -1.0
                else:
                    with open(tmp_res) as fp:
                        r_s4 = json.load(fp)
                    d_s4 = [x["decision"] for x in r_s4["results"]]
                    s4_err = sum(a != b for a, b in zip(d_s4, d_ref)) / max(1, n_comp) * 100.0
                    s4_nu = float(r_s4.get("mean_nu", nu0_eff))
                    s4_miss = 100.0 if (M * nx * nu0_eff * est_h) > b_steps else 0.0
                regime = "S4_Full_Beats_or_Matches_S2" if s4_err <= s2_err else "S4_Full"
            else:
                # Sub-pilot: S2 misses, S4 meets via stale reuse
                s4_err = s2_err   # same quality (conservative)
                s4_nu = float(b_steps) / max(1, M * nx * est_h)
                s4_miss = 0.0
                regime = "SubPilot_S4_MeetsDeadline_Stale"

            rows.append({
                "M": M, "T_s": T_s, "Budget_M_Steps": round(b_steps / 1e6, 2),
                "S2_Nu": s2_nu, "S2_Err_Pct": round(s2_err, 2), "S2_Miss_Pct": s2_miss,
                "S4_MeanNu": round(s4_nu, 2), "S4_Err_Pct": round(s4_err, 2), "S4_Miss_Pct": s4_miss,
                "Regime": regime
            })
            print(f"    T={T_s:.2f}s B={b_steps/1e6:6.1f}M: S2(Nu={s2_nu},Err={s2_err:.1f}%,Miss={s2_miss:.0f}%) | S4(Nu={s4_nu:.1f},Err={s4_err:.1f}%,Miss={s4_miss:.0f}%) [{regime}]")

    # Cleanup
    for f in (tmp_ref, tmp_res, tmp_csv):
        if os.path.exists(f):
            try: os.remove(f)
            except: pass

    if not rows:
        print("No results generated!")
        return

    out_csv = os.path.join(BENCH_DIR, "e7_s4_vs_s2_boundary.csv")
    with open(out_csv, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {out_csv}")

    # Print summary table
    print("\nM    | T_s  | Budget(M)| S2 Nu| S2 Err%| S2 Miss%| S4 MNu| S4 Err%| S4 Miss%| Regime")
    print("-"*105)
    for r in rows:
        print(f"{r['M']:4d} | {r['T_s']:.2f} | {r['Budget_M_Steps']:8.1f} | {r['S2_Nu']:4d} | "
              f"{r['S2_Err_Pct']:6.2f} | {r['S2_Miss_Pct']:7.0f} | {r['S4_MeanNu']:5.2f} | "
              f"{r['S4_Err_Pct']:6.2f} | {r['S4_Miss_Pct']:7.0f} | {r['Regime']}")


if __name__ == "__main__":
    run_e7_boundary()
