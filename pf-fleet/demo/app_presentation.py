"""7-Tab Presentation Dashboard for Mentor / Examiner Demo (5-7 min flow).
Reads existing CSVs (pf-fleet/bench/*.csv) and plots (pf-fleet/plots/*.png),
visualizes round-by-round decision-focused sampling, and runs live E1 proof
via pf_cpu.exe and gpu_engine.exe.
"""

import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fleet Prognostics Presentation Demo", layout="wide", page_icon="⚙️")

sys.path.append(os.path.abspath("pf-fleet/stats"))
from decision_sampler import AllocationBudgetConfig, DecisionFocusedSampler
from variance_decomp import compute_variance_decomposition

st.title("⚙️ Decision-Focused, Deadline-Aware Fleet Prognostics")
st.caption("Preliminary results — algorithm-level simulation with assumed variance structure; real T4 throughput measured separately (novelty to be confirmed by full literature review)")

tabs = st.tabs([
    "1. Problem",
    "2. Fleet View",
    "3. Compute (E6)",
    "4. Real-Time (E7)",
    "5. Validity (E4)",
    "6. Live Proof (E1)",
    "7. Real Data (E9)",
])

# ---------------------------------------------------------------------------
# TAB 1: Problem, one slide
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("1. Problem Statement & Core Idea")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
        - **Operational Question:** Fleet operators decide **Keep** vs. **Replace** per component:
          $$\\text{Replace if } P(\\text{RUL}_i \\le \\tau_i) > p^*$$
        - **Bottleneck in Existing Methods:** Fixed-budget Monte Carlo (e.g., $N_u = 50$ trajectories for every component) wastes compute on components far from the threshold $p^*$.
        - **Proposed Approach (C1 + C2):**
          1. Run a cheap **pilot round** ($N_{u,0} = 4$) for all $M$ components.
          2. Confidently **decided** components ($|\\hat{P}_i - p^*| > z_r \\cdot \\text{SE}_{\\text{cluster}}$) stop early.
          3. Only **undecided** components near $p^*$ receive extra trajectory samples ($N_u^*$).
        """)
    with c2:
        st.info(
            "**Threats to Validity & Provenance**\n"
            "- **Provenance:** **Real Tesla T4 CUDA** = E2 (`M1/M2, G0/G1`), E3 (`M=100..10,000`), E10 (`obs-cast` only), Break-even (`M=10..50`, 2 vCPUs). **OpenMP CPU / GPU-simulator (CPU-executed)** = E1, E4, E9. **Algorithm-level Python sim** = E6 (`Binomial`), E7 (`CostModel`).\n"
            "- **Illustrative vs. Measured:** `E5` ratios (`22.5–30`) were illustrative; `E4` (`80%` vs `95%`) reflects prediction-stage MC error only (filter bias/variance at `Nx=300` unmodeled).\n"
            "- **Engine vs. Sampler & Real Data:** `gpu_cuda_engine.cu` runs fixed `Nx=300, Nu=20`; `E9` has **15 physical units** (`True_RUL=50`). Novelty to be confirmed by full literature review."
        )

# ---------------------------------------------------------------------------
# TAB 2: Fleet view (visual hook)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("2. Fleet View: Round-by-Round Undecided Shrinking")
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        p_star = st.slider("Decision Threshold (p*)", 0.01, 0.20, 0.05, 0.01)
    with col_ctrl2:
        f_boundary = st.slider("Boundary Share (f)", 0.10, 0.60, 0.20, 0.10)
    with col_ctrl3:
        fleet_size = st.select_slider("Fleet Size (M)", options=[100, 300, 1000], value=100)

    # Simulate round-by-round sequential resolution deterministically for (M, f, p*)
    rng = np.random.default_rng(42)
    n_near = int(round(fleet_size * f_boundary))
    near_mask = np.zeros(fleet_size, dtype=bool)
    near_mask[:n_near] = True
    rng.shuffle(near_mask)

    p_true = np.where(
        near_mask,
        np.clip(rng.normal(p_star, 0.04, fleet_size), 0.005, 0.99),
        np.where(rng.random(fleet_size) < 0.25, rng.uniform(0.65, 0.98, fleet_size), rng.uniform(0.001, 0.015, fleet_size)),
    )

    sampler = DecisionFocusedSampler(AllocationBudgetConfig(p_star=p_star))
    Nx = 300
    nu_alloc = np.full(fleet_size, sampler.cfg.Nu0, dtype=int)
    decided = np.zeros(fleet_size, dtype=bool)
    decisions = np.full(fleet_size, -1, dtype=int)  # -1 undecided, 0 keep, 1 replace
    round_undecided = []

    for r in range(sampler.cfg.R_max):
        for i in range(fleet_size):
            if decided[i]:
                continue
            p_j = np.clip(rng.normal(p_true[i], 0.06 / np.sqrt(r + 1), Nx), 0.0, 1.0)
            stats = compute_variance_decomposition(p_j, int(nu_alloc[i]))
            ok, dec = sampler.evaluate_component_decision(stats["P_hat"], stats["SE_cluster"])
            if ok:
                decided[i] = True
                decisions[i] = dec
            else:
                nu_alloc[i] = min(sampler.cfg.Nu_max_total, nu_alloc[i] + 12)
        round_undecided.append(int(np.sum(~decided)))

    # Final classification at deadline for any remaining undecided
    final_decisions = np.where(decisions != -1, decisions, (p_true > p_star).astype(int))

    view_round = st.radio("Grid Snapshot:", ["After Pilot Round (Round 0)", "After Sequential Rounds (Final)"], horizontal=True)
    if "Pilot" in view_round:
        # Recompute round 0 snapshot cleanly
        rng0 = np.random.default_rng(42)
        grid_states = np.full(fleet_size, -1, dtype=int)
        for i in range(fleet_size):
            p_j = np.clip(rng0.normal(p_true[i], 0.06, Nx), 0.0, 1.0)
            stats = compute_variance_decomposition(p_j, sampler.cfg.Nu0)
            ok, dec = sampler.evaluate_component_decision(stats["P_hat"], stats["SE_cluster"])
            grid_states[i] = dec if ok else -1
    else:
        grid_states = decisions

    k1, k2, k3 = st.columns(3)
    k1.metric("Decided Keep (Green)", int(np.sum(grid_states == 0)))
    k2.metric("Decided Replace (Red)", int(np.sum(grid_states == 1)))
    k3.metric("Undecided (Amber)", int(np.sum(grid_states == -1)))

    g_col, r_col = st.columns([3, 2])
    with g_col:
        cols = 25 if fleet_size >= 300 else 10
        rows = int(np.ceil(fleet_size / cols))
        mat = np.full((rows, cols), 2, dtype=int)  # 2 = empty padding
        for idx in range(fleet_size):
            rr, cc = divmod(idx, cols)
            # map -1 -> 2(amber), 0 -> 0(green), 1 -> 1(red), empty -> 3(gray)
            mat[rr, cc] = 2 if grid_states[idx] == -1 else grid_states[idx]
        for idx in range(fleet_size, rows * cols):
            rr, cc = divmod(idx, cols)
            mat[rr, cc] = 3

        cmap = plt.matplotlib.colors.ListedColormap(["#2b9348", "#d90429", "#f4a261", "#e5e5e5"])
        norm = plt.matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
        fig_g, ax_g = plt.subplots(figsize=(8, max(2.8, rows * 0.28)))
        ax_g.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        ax_g.set_title(f"Fleet Grid (M={fleet_size}, f={f_boundary:.0%}, p*={p_star:.2f})", fontsize=10, fontweight="bold")
        st.pyplot(fig_g)

    with r_col:
        fig_r, ax_r = plt.subplots(figsize=(5, 3.4))
        rounds_x = [f"R{r}" for r in range(len(round_undecided))]
        bars = ax_r.bar(rounds_x, round_undecided, color="#f4a261")
        for b, val in zip(bars, round_undecided):
            ax_r.text(b.get_x() + b.get_width() / 2, val, str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_r.set_xlabel("Prediction Round")
        ax_r.set_ylabel("Undecided Components")
        ax_r.set_title("Undecided Count Shrinking per Round", fontsize=10, fontweight="bold")
        ax_r.set_ylim(0, max(1, max(round_undecided)) * 1.18)
        st.pyplot(fig_r)

# ---------------------------------------------------------------------------
# TAB 3: Compute Comparison (E6)
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("3. Compute Comparison: P0 to P5 (Experiment E6 — 10 Seeds)")
    e6_10_path = "pf-fleet/bench/e6_10seeds_summary.csv"
    df_e6 = pd.read_csv(e6_10_path)
    f_sel = st.select_slider("Select Boundary Mix f:", options=sorted(df_e6["f"].unique()), value=0.1)
    sub_e6 = df_e6[df_e6["f"] == f_sel].copy()

    c_bar, c_tbl = st.columns([2, 3])
    with c_bar:
        fig_e6, ax_e6 = plt.subplots(figsize=(6, 3.6))
        colors = ["#6c757d", "#e76f51", "#457b9d", "#1d3557", "#52b788", "#2a9d8f"]
        vals = sub_e6["Steps_Mean"] / 1e6
        bars = ax_e6.bar(sub_e6["Policy"], vals, yerr=sub_e6["Steps_CI95"] / 1e6, capsize=3, color=colors[:len(sub_e6)])
        for b, v in zip(bars, vals):
            ax_e6.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}M", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax_e6.set_ylabel("Mean Particle-Steps (Millions)")
        ax_e6.set_title(f"Algorithmic Compute (Particle-Steps) at f = {f_sel:.0%}", fontsize=10, fontweight="bold")
        ax_e6.set_ylim(0, max(vals) * 1.20)
        st.pyplot(fig_e6)
    with c_tbl:
        disp_e6 = pd.DataFrame({
            "Policy": sub_e6["Policy"],
            "Particle-Steps (M)": sub_e6.apply(lambda r: f"{r['Steps_Mean']/1e6:.2f} ± {r['Steps_CI95']/1e6:.2f}", axis=1),
            "Mean Nu": sub_e6.apply(lambda r: f"{r['Mean_Nu']:.2f} ± {r['Nu_CI95']:.2f}", axis=1),
            "Decision Error (%)": sub_e6.apply(lambda r: f"{r['Error_Mean_Pct']:.2f}% ± {r['Error_CI95_Pct']:.2f}%", axis=1),
            "Undecided": sub_e6["Undecided_Mean"].map(lambda x: f"{x*100:.2f}%"),
        })
        st.dataframe(disp_e6, width="stretch", hide_index=True)
        st.info(
            "**Disclosure:** Algorithm-level simulation with assumed variance structure (`Binomial(Nu, p_j)/Nu`, 10 seeds, M=300; `|p_true - p*| < 0.03` count: `f=0.1 → 0`, `f=0.3 → 13`, `f=0.6 → 23`). "
            "Measures **algorithmic compute reduction (particle-steps)**; under GPU mapping `M1`, `Nu < 32` pads to 32 warp lanes."
        )

# ---------------------------------------------------------------------------
# TAB 4: Real-Time View (E7)
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("4. Real-Time Deadline Scheduler (Experiment E7, 10 Seeds, T = 0.5 s)")
    df_e7 = pd.read_csv("pf-fleet/bench/e7_10seeds_summary.csv")
    c_l, c_r = st.columns([3, 2])
    with c_l:
        disp_e7 = pd.DataFrame({
            "Policy": df_e7["Policy"],
            "T (s)": df_e7["T_s"],
            "Miss Rate (%)": df_e7.apply(lambda r: f"{r['Miss_Pct_Mean']:.1f}% ± {r['Miss_CI95']:.1f}%", axis=1),
            "Decision Error (%)": df_e7.apply(lambda r: f"{r['Error_Pct_Mean']:.2f}% ± {r['Error_Pct_CI95']:.2f}%", axis=1),
            "Staleness": df_e7["Staleness_Mean"].map(lambda x: f"{x:.2f}"),
            "Mean Nu": df_e7.apply(lambda r: f"{r['Nu_Mean']:.2f} ± {r['Nu_CI95']:.2f}", axis=1),
        })
        st.dataframe(disp_e7, width="stretch", hide_index=True)
        st.caption(
            "10 seeds, M=100, 30 intervals/seed. **Disclosure:** `CostModel` timing (not live GPU). "
            "`S0` misses 100% of deadlines (decisions arrive late). "
            "At `M=100, T=0.5s`, `S4` matches `S2` error (`1.34%` vs `1.30%`) with fewer samples (`Nu=9.25` vs `33.0`). "
            "**Known limitation:** `S4`'s advantage is not yet demonstrated at tight budgets (at `M=1,000, T=0.5s`, `Nu0=4` exceeds `b_steps`)."
        )
    with c_r:
        if os.path.exists("pf-fleet/plots/fig5_scheduler_e7.png"):
            st.image("pf-fleet/plots/fig5_scheduler_e7.png", caption="Scheduler Miss Rate & Allocated Nu (E7)")

# ---------------------------------------------------------------------------
# TAB 5: Interval Validity (E4)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("5. Interval Coverage: Cluster-Robust vs. Naive (Experiment E4)")
    df_e4 = pd.read_csv("pf-fleet/bench/e4_coverage_results.csv")
    c_l, c_r = st.columns([2, 3])
    with c_l:
        st.dataframe(df_e4, width="stretch", hide_index=True)
        bin_df = pd.DataFrame([
            {"P_ref Bin": "[0.00, 0.05)", "n": 38, "SE_cluster": "89.5%", "SE_naive": "76.3%"},
            {"P_ref Bin": "[0.05, 0.20)", "n": 4, "SE_cluster": "75.0%", "SE_naive": "50.0%"},
            {"P_ref Bin": "[0.20, 0.80)", "n": 16, "SE_cluster": "43.8%", "SE_naive": "6.2%"},
            {"P_ref Bin": "[0.80, 1.01]", "n": 42, "SE_cluster": "85.7%", "SE_naive": "73.8%"},
        ])
        st.dataframe(bin_df, width="stretch", hide_index=True)
        st.warning(
            "**Monte Carlo error of the prediction stage only:** `SE_cluster` (80.0%) improves by +17.0% over `SE_naive` (63.0%), "
            "but both undercover vs. 95% nominal — collapsing in `[0.20, 0.80)` (`43.8%`) where filter-stage (`Nx=300`) variance/bias against `Nx=5,000` is unmodeled."
        )
    with c_r:
        if os.path.exists("pf-fleet/plots/fig3_coverage_e4.png"):
            st.image("pf-fleet/plots/fig3_coverage_e4.png", caption="Empirical 95% CI Coverage (E4)")

# ---------------------------------------------------------------------------
# TAB 6: Live Proof (E1)
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("6. Live Proof: pf_cpu.exe vs. GPU-simulator (CPU-executed) (E1 Agreement)")
    st.caption("Runs compiled C++ OpenMP CPU baseline (`pf_cpu.exe`, seeded per component ID) and OpenMP GPU-simulator (CPU-executed, `gpu_engine.exe`) live on `fleet_100.json`.")

    if st.button("▶ Run Live E1 Comparison (M=100, Nx=300, Nu=20)"):
        with st.spinner("Executing pf_cpu.exe and gpu_engine.exe..."):
            subprocess.run([
                "pf-fleet/cpu/pf_cpu.exe", "--fleet", "pf-fleet/fleet/fleet_100.json",
                "--Nx", "300", "--Nu", "20", "--threads", "4", "--output", "pf-fleet/cpu/live_e1_cpu.json"
            ], check=True)
            subprocess.run([
                "pf-fleet/gpu/gpu_engine.exe", "--fleet", "pf-fleet/fleet/fleet_100.json",
                "--Nx", "300", "--Nu", "20", "--mapping", "M1", "--output", "pf-fleet/gpu/live_e1_gpu.json"
            ], check=True)

        with open("pf-fleet/cpu/live_e1_cpu.json") as f:
            cpu_res = json.load(f)
        with open("pf-fleet/gpu/live_e1_gpu.json") as f:
            gpu_res = json.load(f)

        cpu_ruls = np.array([c["median_rul"] for c in cpu_res["results"]])
        gpu_ruls = np.array([c["median_rul"] for c in gpu_res["results"]])
        cpu_p = np.array([c["P_hat"] for c in cpu_res["results"]])
        gpu_p = np.array([c["P_hat"] for c in gpu_res["results"]])
        cpu_se = np.array([c["SE_cluster"] for c in cpu_res["results"]])
        gpu_se = np.array([c["SE_cluster"] for c in gpu_res["results"]])

        rmse_cpu = float(np.sqrt(np.mean(cpu_ruls ** 2)))
        rmse_gpu = float(np.sqrt(np.mean(gpu_ruls ** 2)))
        rmse_rel_diff = abs(rmse_gpu - rmse_cpu) / max(1e-9, rmse_cpu)
        mae_p = float(np.mean(np.abs(gpu_p - cpu_p)))

        dec_cpu = (cpu_p > 0.05).astype(int)
        dec_gpu = (gpu_p > 0.05).astype(int)
        agree = float(np.mean(dec_cpu == dec_gpu))
        se_comb = np.sqrt(cpu_se ** 2 + gpu_se ** 2)
        within_2se = float(np.mean(np.abs(gpu_p - cpu_p) <= 2.0 * se_comb))
        diff_ids = [cpu_res["results"][i]["id"] for i in range(len(dec_cpu)) if dec_cpu[i] != dec_gpu[i]]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RMSE Rel Diff", f"{rmse_rel_diff*100:.2f}%", delta="Target < 2.0%")
        m2.metric("Within 2*SE_comb", f"{within_2se*100:.1f}%")
        m3.metric("Decision Agreement", f"{agree*100:.1f}%")
        m4.metric("CPU / Sim Time", f"{cpu_res['wall_time_sec']:.2f}s / {gpu_res['wall_time_sec']:.2f}s")

        st.write(f"**Disagreeing Component IDs ({len(diff_ids)} / {len(dec_cpu)}):** `{diff_ids}` (Earlier `test_e1_correctness.py` `97.0%` run had 3 borderline IDs near `p*=0.05`: `42, 77, 91`.)")

    if os.path.exists("pf-fleet/bench/id77_50seeds.csv"):
        df_77 = pd.read_csv("pf-fleet/bench/id77_50seeds.csv")
        fig_77, ax_77 = plt.subplots(figsize=(7, 3.0))
        ax_77.hist(df_77["P_hat"], bins=12, color="#457b9d", edgecolor="white", alpha=0.88)
        ax_77.axvline(0.05, color="#d90429", linestyle="--", linewidth=2, label="Threshold p* = 0.05")
        ax_77.axvline(0.0764, color="#2b9348", linestyle="-", linewidth=2, label="Ref (Nx=20k) = 0.0764")
        ax_77.axvline(df_77["P_hat"].mean(), color="#f4a261", linestyle=":", linewidth=2, label=f"CPU Nx=300 mean = {df_77['P_hat'].mean():.4f}")
        ax_77.set_xlabel("ID 77 P_hat across 50 CPU seeds (Nx=300, Nu=20)")
        ax_77.set_ylabel("Count")
        ax_77.set_title("Borderline Unit ID 77: Decision Flips Across Seeds (Consistent with Filter Bias)", fontsize=10, fontweight="bold")
        ax_77.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_77)

# ---------------------------------------------------------------------------
# TAB 7: T4 + Real Data (E9)
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("7. Real Tesla T4 Throughput, Break-Even & Real NASA Data (E9)")
    t4_c1, t4_c2 = st.columns(2)
    with t4_c1:
        st.markdown("**Real Tesla T4 Throughput (`M2 + G1, FP64`):** `3.40e8` steps/s (`M=1,000`) → `4.43e8` steps/s (`M=10,000`, `7.23s`).")
        be_data = pd.DataFrame([
            {"M": 10, "CPU_s": 0.2142, "CPU_std": 0.0660, "GPU_s": 0.3939, "GPU_std": 0.0253},
            {"M": 15, "CPU_s": 0.5425, "CPU_std": 0.2185, "GPU_s": 0.4929, "GPU_std": 0.1511},
            {"M": 20, "CPU_s": 0.7317, "CPU_std": 0.2023, "GPU_s": 0.3873, "GPU_std": 0.0710},
            {"M": 25, "CPU_s": 0.6946, "CPU_std": 0.0532, "GPU_s": 0.3458, "GPU_std": 0.0371},
            {"M": 50, "CPU_s": 1.5255, "CPU_std": 0.2832, "GPU_s": 0.5401, "GPU_std": 0.1250},
        ])
        fig_be, ax_be = plt.subplots(figsize=(6, 3.0))
        ax_be.errorbar(be_data["M"], be_data["CPU_s"], yerr=be_data["CPU_std"], fmt="o-", color="#e76f51", capsize=3, label="CPU End-to-End (2 vCPUs)")
        ax_be.errorbar(be_data["M"], be_data["GPU_s"], yerr=be_data["GPU_std"], fmt="s-", color="#2a9d8f", capsize=3, label="T4 GPU End-to-End")
        ax_be.set_xlabel("Fleet Size M")
        ax_be.set_ylabel("Wall Time (s)")
        ax_be.set_title("End-to-End Break-Even (~15-20 components, 2 vCPUs)", fontsize=9.5, fontweight="bold")
        ax_be.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_be)
    with t4_c2:
        st.dataframe(be_data, width="stretch", hide_index=True)
        st.caption("Real hardware numbers (10 repeats, warm-up dropped); real-data E9 results below are preliminary.")

    df_e9 = pd.read_csv("pf-fleet/bench/e9_real_data_evaluation.csv")
    c_l, c_r = st.columns([3, 2])
    with c_l:
        acc = df_e9["Decision_Correct"].mean() * 100
        mae = df_e9["RUL_Absolute_Error"].mean()
        st.markdown(f"**Overall Decision Accuracy:** `{acc:.1f}%` ({int(df_e9['Decision_Correct'].sum())}/{len(df_e9)}) | **Mean RUL Abs Error:** `{mae:.1f} cycles`")
        st.warning(
            "**One-sided metric caveat:** All 15 units are evaluated at `True_RUL = 50` (so ground truth is `Replace` for 15/15; an always-replace baseline scores `15/15`). "
            "Multi-cut-point evaluation (`True_RUL = 20, 50, 100, 150`) and multi-sensor C-MAPSS fusion are pending."
        )
        st.dataframe(df_e9, width="stretch", hide_index=True)
    with c_r:
        if os.path.exists("pf-fleet/plots/checkpoint_battery_bearing_rul.png"):
            st.image("pf-fleet/plots/checkpoint_battery_bearing_rul.png", caption="Real NASA Battery & Bearing RUL Checkpoint")
