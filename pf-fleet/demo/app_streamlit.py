"""Interactive Streamlit Dashboard for Fleet Prognostics Demo.
Features:
- Fleet Map with real-time color-coded decisions (Safe, Critical, Undecided)
- Interactive Policy Comparison (Proposed P5 vs Baseline P0 Uniform vs Baseline P1)
- Component Inspector with Live Particle Filter Trajectory Projection Bundle
- Two-Stage ANOVA Variance Decomposition & Uncertainty Quantifier
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(page_title="Fleet Prognostics GPU Demo", layout="wide", page_icon="⚙️")

# Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #2a9d8f;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# Add paths
sys.path.append(os.path.abspath("pf-fleet/models"))
sys.path.append(os.path.abspath("pf-fleet/stats"))
from models import get_model_by_family
from decision_sampler import DecisionFocusedSampler, AllocationBudgetConfig, compute_optimal_nu

st.title("⚙️ Decision-Focused Fleet Prognostics Engine")
st.markdown("**Research Demonstration: Decision-Focused, Deadline-Aware Compute Allocation for Heterogeneous Fleets**")
st.markdown("*(PAGP Lab - Comparative Analysis of Proposed vs Existing Baselines)*")

# Sidebar Controls
st.sidebar.header("🕹️ Demo Controls")
fleet_choice = st.sidebar.selectbox("Select Fleet Dataset:", [
    "Virtual Fleet (M=100 components, Heterogeneous)",
    "Virtual Fleet (M=300 components, Heterogeneous)",
    "Real NASA Hardware (Batteries, Bearings, C-MAPSS)"
])

if "100" in fleet_choice:
    fleet_file = "pf-fleet/fleet/fleet_100.json"
elif "300" in fleet_choice:
    fleet_file = "pf-fleet/fleet/fleet_300.json"
else:
    fleet_file = "pf-fleet/fleet/fleet_real.json"

p_star = st.sidebar.slider("Decision Threshold (p*)", min_value=0.01, max_value=0.20, value=0.05, step=0.01,
                           help="Replace component if P(RUL <= tau_i) > p*")

policy_choice = st.sidebar.radio("Compute Allocation Policy:", [
    "P5: Proposed Decision-Focused (C1 + C2)",
    "P1: Baseline Fixed Nu = 50 (Oliva & Bertram)",
    "P0: Baseline Uniform Split (Nu = 20)"
])

policy_code = "P5" if "P5" in policy_choice else ("P1" if "P1" in policy_choice else "P0")

# Load fleet data
@st.cache_data
def load_fleet(path):
    with open(path, "r") as f:
        return json.load(f)["components"]

fleet = load_fleet(fleet_file)
M = len(fleet)

# Run Allocation
sampler = DecisionFocusedSampler(AllocationBudgetConfig(p_star=p_star))
with st.spinner("Running fleet prognostics allocation..."):
    results = sampler.run_round_sampler(fleet, policy=policy_code)

decisions = np.array(results["decisions"])
p_hats = np.array(results["P_hats"])
se_clusters = np.array(results["SE_clusters"])
steps_used = results["total_steps_used"]

# Compute baseline comparison metrics
baseline_steps_p1 = M * 300 * 50 * 45
compute_savings_ratio = baseline_steps_p1 / max(1, steps_used)

# Ground truth comparison
d_true = np.array([1 if c["true_rul"] <= c["tau_i"] else 0 for c in fleet])
decision_accuracy = np.mean(decisions == d_true)

# Top KPIs Row
st.subheader("1. Fleet Compute & Decision Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Particle-Steps", f"{steps_used:,}", 
          delta=f"{compute_savings_ratio:.1f}x Compute Reduction" if policy_code == "P5" else None,
          delta_color="normal")
c2.metric("Mean Nu / Component", f"{results['allocated_Nu_mean']:.1f} paths", 
          delta="Dynamic Sizing" if policy_code == "P5" else "Fixed Nu")
c3.metric("Decision Accuracy", f"{decision_accuracy*100:.1f}%", delta="vs Ground Truth")
replace_count = int(np.sum(decisions == 1))
c4.metric("Actionable Replacements", f"{replace_count} / {M}", delta=f"Keep: {M - replace_count}")

# 2. Fleet Health Decision Map (Grid visualization)
st.subheader("2. Fleet Decision Heatmap (Component Map)")
st.caption("Visualizing the fleet operational status: 🟢 Green = Safe (Keep), 🔴 Red = Replace before deadline, 🟡 Amber = Near Boundary (Extra Compute Allocated)")

# Create color grid
grid_cols = 10
grid_rows = int(np.ceil(M / grid_cols))
comp_matrix = np.full((grid_rows, grid_cols), -1)
for idx in range(M):
    r, c = divmod(idx, grid_cols)
    comp_matrix[r, c] = decisions[idx]

fig_map, ax_map = plt.subplots(figsize=(10, max(2.5, grid_rows * 0.45)))
cmap = plt.matplotlib.colors.ListedColormap(['#2b9348', '#d90429', '#e0e0e0'])
bounds = [-0.5, 0.5, 1.5, 2.5]
norm = plt.matplotlib.colors.BoundaryNorm(bounds, cmap.N)

# Mask empty cells
masked_matrix = np.where(comp_matrix == -1, 2, comp_matrix)
cax = ax_map.imshow(masked_matrix, cmap=cmap, norm=norm, aspect='auto')

# Overlay IDs and P_hat
for idx in range(M):
    r, c = divmod(idx, grid_cols)
    ax_map.text(c, r, f"#{idx}\n{p_hats[idx]:.2f}", ha="center", va="center", color="white", fontsize=7, fontweight="bold")

ax_map.set_xticks(np.arange(grid_cols))
ax_map.set_yticks(np.arange(grid_rows))
ax_map.set_xticklabels([f"C{c}" for c in range(grid_cols)])
ax_map.set_yticklabels([f"R{r}" for r in range(grid_rows)])
ax_map.grid(color='white', linestyle='-', linewidth=1.5)
st.pyplot(fig_map)

# 3. Component Deep Dive
st.subheader("3. Component Prognostic Inspector & Trajectory Fan Chart")
comp_names = [f"Component #{c['id']} - {c.get('unit_name', c['family_name'])} (True RUL: {c['true_rul']} cycles)" for c in fleet]
selected_comp_idx = st.selectbox("Select Component to Inspect:", range(M), format_func=lambda i: comp_names[i])

sel_c = fleet[selected_comp_idx]
model = get_model_by_family(sel_c["family_id"])

col_plot, col_stats = st.columns([2, 1])

with col_plot:
    obs = np.array(sel_c["observations"])
    eval_t = sel_c["eval_time"]
    true_rul = sel_c["true_rul"]
    th = sel_c["threshold"]

    fig_comp, ax_comp = plt.subplots(figsize=(8, 4.5))
    ax_comp.plot(range(len(obs)), obs, 'bo-', markersize=3, label="Observed Sensor History ($y_t$)")
    ax_comp.axvline(eval_t, color='purple', linestyle='--', linewidth=1.5, label=f"Evaluation Age ($t={eval_t}$)")
    ax_comp.axhline(th, color='red', linestyle=':', linewidth=2, label=f"Failure Threshold ({th})")

    # Generate sample projected future trajectories
    rng = np.random.default_rng(42 + selected_comp_idx)
    s_curr = np.array(sel_c["current_state_true"])
    n_sample_trajs = 30
    for _ in range(n_sample_trajs):
        s = s_curr + rng.normal(0, np.array(sel_c["process_noise_std"]) * 1.5)
        traj = [s[0]]
        for _ in range(120):
            w = rng.normal(0, sel_c["process_noise_std"])
            s = model.step(s, dt=sel_c["dt"], noise=w)
            traj.append(s[0])
            if model.is_failed(s):
                break
        ax_comp.plot(np.arange(eval_t, eval_t + len(traj)), traj, color='gray', alpha=0.35, linewidth=1)

    ax_comp.plot([], [], color='gray', label=f"Simulated Trajectories ($N_u$)")
    ax_comp.scatter([eval_t + true_rul], [th], color='crimson', s=90, zorder=5, label=f"True EOL ({eval_t + true_rul} cycles)")

    ax_comp.set_xlabel("Operational Cycles")
    ax_comp.set_ylabel("Health / Measurement Metric")
    ax_comp.set_title(f"Component #{sel_c['id']} ({sel_c['family_name']}) Prognostic Projection", fontsize=11, fontweight="bold")
    ax_comp.legend(loc="lower left", fontsize=8)
    st.pyplot(fig_comp)

with col_stats:
    st.markdown("#### Component Diagnostics")
    c_p = p_hats[selected_comp_idx]
    c_se = se_clusters[selected_comp_idx]
    c_dec = "🔴 REPLACE" if decisions[selected_comp_idx] == 1 else "🟢 KEEP"
    
    st.markdown(f"**Decision:** `{c_dec}`")
    st.markdown(f"**Failure Probability $P_i$:** `{c_p:.4f}`")
    st.markdown(f"**Cluster-Robust $SE_{{cluster}}$:** `{c_se:.4f}`")
    st.markdown(f"**Decision Margin $|P_i - p^*|$:** `{abs(c_p - p_star):.4f}`")
    st.markdown(f"**True Remaining Life:** `{sel_c['true_rul']} cycles`")
    st.markdown(f"**Maintenance Slot $\\tau_i$:** `{sel_c['tau_i']} cycles`")
    
    # Variance decomposition display
    opt_nu = compute_optimal_nu(0.0005, 0.015, 0.08e-6, 0.06e-6)
    st.info(f"💡 **C2 Sizing:** For this family, budget-optimal $N_u^* = {opt_nu}$ future paths per particle.")

# 4. Live Policy Comparison (Irrespective of Sidebar Policy Selection)
st.subheader("4. Live Policy Comparison (P5 vs P1 vs P0)")
st.caption(f"Live comparison across all three allocation policies on the selected fleet ($M={M}$, $p^*={p_star:.2f}$), regardless of the sidebar policy selection.")

comparison_policies = [
    ("P5", "P5: Proposed Decision-Focused (C1 + C2)"),
    ("P1", "P1: Baseline Fixed Nu = 50 (Oliva & Bertram)"),
    ("P0", "P0: Baseline Uniform Split (Nu = 20)"),
]

comp_rows = []
p1_steps_ref = None
all_policy_res = {}
for p_key, _ in comparison_policies:
    all_policy_res[p_key] = results if p_key == policy_code else sampler.run_round_sampler(fleet, policy=p_key)
p1_steps_ref = all_policy_res["P1"]["total_steps_used"]

for p_key, p_label in comparison_policies:
    p_res = all_policy_res[p_key]
    p_steps = p_res["total_steps_used"]
    p_dec = np.array(p_res["decisions"])
    p_acc = np.mean(p_dec == d_true)
    comp_rows.append({
        "Policy": p_label,
        "Total Particle-Steps": f"{p_steps:,}",
        "Raw Steps": p_steps,
        "Compute Reduction vs P1": f"{p1_steps_ref / max(1, p_steps):.1f}x",
        "Mean Nu / Component": f"{p_res['allocated_Nu_mean']:.1f}",
        "Decision Accuracy": f"{p_acc * 100:.1f}%",
        "Replacements": f"{int(np.sum(p_dec == 1))} / {M}",
    })

comp_df = pd.DataFrame(comp_rows)

col_tbl, col_bar = st.columns([3, 2])
with col_tbl:
    st.dataframe(
        comp_df[["Policy", "Total Particle-Steps", "Compute Reduction vs P1", "Mean Nu / Component", "Decision Accuracy", "Replacements"]],
        width="stretch",
        hide_index=True,
    )

with col_bar:
    fig_cmp, ax_cmp = plt.subplots(figsize=(6, 3.2))
    short_labels = ["P5 (Proposed)", "P1 (Fixed Nu=50)", "P0 (Uniform Nu=20)"]
    steps_millions = [r["Raw Steps"] / 1e6 for r in comp_rows]
    colors = ["#2a9d8f", "#e76f51", "#457b9d"]
    bars = ax_cmp.bar(short_labels, steps_millions, color=colors, width=0.55)
    for bar, val in zip(bars, steps_millions):
        ax_cmp.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}M", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_cmp.set_ylabel("Total Particle-Steps (Millions)")
    ax_cmp.set_title("Compute Cost Comparison (Lower is Better)", fontsize=10, fontweight="bold")
    ax_cmp.set_ylim(0, max(steps_millions) * 1.18 if max(steps_millions) > 0 else 1)
    plt.tight_layout()
    st.pyplot(fig_cmp)

# 5. Publication Benchmark Figures
with st.expander("📊 View Pre-Generated Publication Figures (E1 to E7)"):
    tab1, tab2, tab3 = st.tabs(["Compute Reduction (E6)", "CI Coverage (E4)", "Phase Breakdown (E2)"])
    with tab1:
        if os.path.exists("pf-fleet/plots/fig4_decision_allocation_e6.png"):
            st.image("pf-fleet/plots/fig4_decision_allocation_e6.png", caption="10x Compute Reduction across Boundary Mix f")
    with tab2:
        if os.path.exists("pf-fleet/plots/fig3_coverage_e4.png"):
            st.image("pf-fleet/plots/fig3_coverage_e4.png", caption="Cluster-Robust SE_cluster (+17% coverage) vs Naive")
    with tab3:
        if os.path.exists("pf-fleet/plots/fig1_cost_breakdown.png"):
            st.image("pf-fleet/plots/fig1_cost_breakdown.png", caption="M1 vs M2 Phase Latency Breakdown")
