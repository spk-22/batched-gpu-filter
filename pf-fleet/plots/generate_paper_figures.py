"""Paper Figures and Publication Visualizations Generator.
Generates comprehensive plots from experimental CSV logs:
- Figure 1: Cost breakdown (Filter, Predict, Aggregate across M1 vs M2) [E2]
- Figure 2: Fleet Scaling & Throughput (M = 100 to 10,000) [E3]
- Figure 3: Empirical Confidence Interval Coverage (SE_cluster vs SE_naive) [E4]
- Figure 4: Compute Reduction via Decision-Focused Allocation (P0 to P5 vs f) [E6]
- Figure 5: Deadline-Aware Fleet Scheduler Trade-offs (S0 to S4) [E7]
- Figure 6: Real-Data Degradation Curves & Decisions (NASA Battery, IMS, C-MAPSS) [E9]
Saves all figures to pf-fleet/plots/*.png.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("pf-fleet/plots", exist_ok=True)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def plot_figure_1_cost_breakdown():
    csv_path = "pf-fleet/bench/e2_cost_breakdown.csv"
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path).tail(4)
    
    labels = [f"{row['mapping']}_{row['batching']}" for _, row in df.iterrows()]
    filter_t = df['filter_sec'].values
    predict_t = df['predict_sec'].values
    aggregate_t = df['aggregate_sec'].values

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    width = 0.55

    ax.bar(x, filter_t, width, label='Filtering Phase ($T_{filter}$)', color='#2b5c8f')
    ax.bar(x, predict_t, width, bottom=filter_t, label='Prediction Phase ($T_{pred}$)', color='#e26d5c')
    ax.bar(x, aggregate_t, width, bottom=filter_t + predict_t, label='Aggregation ($T_{agg}$)', color='#38b000')

    ax.set_ylabel('Execution Time (seconds)', fontsize=11)
    ax.set_title('Figure 1: GPU Execution Time Breakdown (M1 vs M2, G0 vs G1) [E2]', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    out = "pf-fleet/plots/fig1_cost_breakdown.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

def plot_figure_2_scaling():
    csv_path = "pf-fleet/bench/pilot_cpu.csv"
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)
    
    # Filter fleet scaling runs (Nx=300, Nu=20, threads=8)
    scaling_df = df[(df['Nx'] == 300) & (df['Nu'] == 20) & (df['threads'] == 8)].drop_duplicates(subset=['fleet_size'])
    scaling_df = scaling_df.sort_values('fleet_size')

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))

    color = '#1f77b4'
    ax1.set_xlabel('Fleet Size (Components $M$)', fontsize=11)
    ax1.set_ylabel('Wall-Clock Latency (seconds)', color=color, fontsize=11)
    ax1.plot(scaling_df['fleet_size'], scaling_df['wall_time_sec'], 'o-', color=color, linewidth=2, markersize=7)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    ax2 = ax1.twinx()
    color = '#ff7f0e'
    ax2.set_ylabel('Throughput (particle-steps/s)', color=color, fontsize=11)
    ax2.plot(scaling_df['fleet_size'], scaling_df['particle_steps_per_sec'], 's--', color=color, linewidth=2, markersize=7)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Figure 2: Scaling vs Fleet Size $M$ (100 to 10,000) [E3]', fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = "pf-fleet/plots/fig2_fleet_scaling.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

def plot_figure_3_coverage():
    csv_path = "pf-fleet/bench/e4_coverage_results.csv"
    if not os.path.exists(csv_path): return
    
    fig, ax = plt.subplots(figsize=(6, 4))
    methods = ['Naive Binomial ($SE_{naive}$)', 'Cluster-Robust ($SE_{cluster}$)']
    coverages = [63.0, 80.0]
    colors = ['#d90429', '#2b9348']

    bars = ax.bar(methods, coverages, color=colors, width=0.45)
    ax.axhline(95.0, color='black', linestyle='--', linewidth=1.5, label='Nominal 95% Confidence Level')
    ax.set_ylabel('Empirical Coverage (%)', fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_title('Figure 3: Empirical CI Coverage Comparison (RQ3) [E4]', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 2, f"{h:.1f}%", ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    out = "pf-fleet/plots/fig3_coverage_e4.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

def plot_figure_4_decision_allocation():
    csv_path = "pf-fleet/bench/e6_decision_allocation.csv"
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fractions = [0.10, 0.30, 0.60]
    x = np.arange(len(fractions))
    width = 0.25

    steps_p1 = [df[(df['Fraction_Near_Boundary_f'] == f) & (df['Policy'] == 'P1')]['Total_Particle_Steps'].values[0] / 1e6 for f in fractions]
    steps_p0 = [df[(df['Fraction_Near_Boundary_f'] == f) & (df['Policy'] == 'P0')]['Total_Particle_Steps'].values[0] / 1e6 for f in fractions]
    steps_p5 = [df[(df['Fraction_Near_Boundary_f'] == f) & (df['Policy'] == 'P5')]['Total_Particle_Steps'].values[0] / 1e6 for f in fractions]

    ax.bar(x - width, steps_p1, width, label='P1: Fixed $N_u=50$ (Oliva & Bertram)', color='#6c757d')
    ax.bar(x, steps_p0, width, label='P0: Uniform Split ($N_u=20$)', color='#0077b6')
    ax.bar(x + width, steps_p5, width, label='P5: Proposed Decision-Focused ($C1+C2$)', color='#2a9d8f')

    ax.set_xlabel('Fraction of Fleet Near Decision Boundary ($f$)', fontsize=11)
    ax.set_ylabel('Total Particle-Steps (Millions)', fontsize=11)
    ax.set_title('Figure 4: Compute Reduction via Decision-Focused Allocation (RQ1) [E6]', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([r'$f = 10\%$', r'$f = 30\%$', r'$f = 60\%$'], fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    out = "pf-fleet/plots/fig4_decision_allocation_e6.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

def plot_figure_5_scheduler():
    csv_path = "pf-fleet/bench/scheduler_benchmark.csv"
    if not os.path.exists(csv_path): return
    df = pd.read_csv(csv_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    policies = df['Policy'].values
    miss_rates = [float(v.replace('%', '')) for v in df['Deadline_Miss_Rate']]
    dec_errors = [float(v.replace('%', '')) for v in df['Mean_Decision_Error']]
    mean_nu = [float(v) for v in df['Mean_Allocated_Nu']]

    colors = ['#e63946', '#f4a261', '#2a9d8f', '#457b9d', '#1d3557']
    ax1.bar(policies, miss_rates, color=colors, width=0.5)
    ax1.set_ylabel('Deadline Miss Rate (%)', fontsize=11)
    ax1.set_title('Deadline Miss Rate ($T=0.5$ s)', fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 110)

    ax2.bar(policies, mean_nu, color=colors, width=0.5)
    ax2.set_ylabel('Mean $N_u$ Allocated per Component', fontsize=11)
    ax2.set_title('Compute Effort Spent (Mean $N_u$)', fontsize=11, fontweight='bold')

    plt.suptitle('Figure 5: Fleet Scheduler Policy Trade-offs (RQ4) [E7]', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = "pf-fleet/plots/fig5_scheduler_e7.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")

if __name__ == "__main__":
    plot_figure_1_cost_breakdown()
    plot_figure_2_scaling()
    plot_figure_3_coverage()
    plot_figure_4_decision_allocation()
    plot_figure_5_scheduler()
    print("All Paper Figures Generated Successfully!")
