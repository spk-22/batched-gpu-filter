# Decision-Focused, Deadline-Aware Compute Allocation for Batched GPU Prognostics of Heterogeneous Component Fleets

## Technical Implementation Report and Empirical Results

---

### 1. Executive Summary

This report documents the end-to-end implementation and empirical findings of the revised research proposal: **Decision-Focused, Deadline-Aware Compute Allocation for Batched GPU Prognostics of Heterogeneous Component Fleets**.

The core insight developed in this work addresses the key limitation of prior GPU prognostics: prior GPU acceleration works (e.g. Gorospe et al., PHM 2017) uniformly evaluate all fleet components with fixed particle budgets, ignoring the fact that fleet operators make discrete maintenance replacement decisions:
$$\text{Replace component } i \text{ at next scheduled maintenance } \tau_i \iff P_i = P(RUL_i \le \tau_i) > p^*$$

Across any operational fleet, only a small fraction $f$ of components lie near the decision boundary $p^*$ at inspection time. Components far from the boundary ($P_i \approx 0.0$ or $P_i \approx 1.0$) can be resolved with very few samples, while compute effort should be concentrated sequentially only where decision uncertainty remains.

---

### 2. Implemented Architecture & Repository Map

```
pf-fleet/
  data/
    extract_data.py               # Preprocesses raw .mat/.txt into cleaned arrays
    processed/                    # Cleaned NPZ arrays for all 5 datasets
  models/
    models.py                     # 4 degradation families in Python (Battery, Bearing, Turbofan, Crack)
    models.hpp                    # High-performance C++ inline/device functions
    test_models.py                # Equivalence tests for noise-free trajectory propagation
  fleet/
    fleet_generator.py            # Reproducible virtual fleet generator (M=100 to 10,000, age mix knob f)
    fleet_100.json ... 10000.json # Generated virtual fleet files across scaling ladder
    fleet_real.json               # Real-data replay fleet (15 physical units: NASA Battery, IMS, C-MAPSS)
  stats/
    stats.hpp / variance_decomp.py# Two-Stage ANOVA variance decomposition (MS_between, MS_within, sigma_b2, sigma_w2)
    allocation.hpp                # C2: Nu* = sqrt((c_x / c_u)*(sigma_w2 / sigma_b2)) & Nx* sizing
    decision_sampler.py           # C1: Decision-focused round-based sampler with Bonferroni alpha-spending
  cpu/
    particle_filter.hpp           # Templated C++ SIR particle filter with systematic resampling
    pf_cpu_main.cpp               # B0 (Sequential) & B1 (OpenMP fleet-parallel) baseline driver
    progpy_baseline.py            # B2: progpy-compatible comparator
    pf_cpu.exe                    # Compiled optimized CPU binary
  gpu/
    gpu_types.cuh                 # Structure-of-Arrays (SoA) layout descriptors
    device_models.cuh             # CUDA device models and Philox PRNG in registers
    kernels_filter.cuh            # Segmented filter propagation & resampling
    kernels_predict.cuh           # M1 (warp-trajectories) & M2 (warp-particles) prediction & ANOVA
    gpu_engine.cu                 # Full CUDA C++ compilation unit
    gpu_sim.hpp / gpu_sim_main.cpp# GPU simulation & execution harness
    gpu_engine.exe                # Compiled GPU engine binary
  scheduler/
    cost_model.py                 # Performance & latency cost model (c_x, c_u, throughput, margin)
    fleet_scheduler.py            # Real-time deadline-aware fleet scheduler (Policies S0 to S4)
  eval/
    metrics.py                    # Prognostics accuracy (RMSE, MAE) & Decision metrics (FPR, FNR)
    test_e1_correctness.py        # Experiment E1 Correctness Gate
    compare_cpu_baselines.py      # B0 vs B1 vs B2 cross-validation
  bench/
    pilot_cpu.csv                 # CPU baseline scaling & throughput log
    gpu_benchmarks.csv            # GPU engine timing log
    e2_cost_breakdown.csv         # Experiment E2 breakdown log
    e4_coverage_results.csv       # Experiment E4 CI coverage log
    e5_nx_nu_tradeoff.csv         # Experiment E5 optimal Nu* log
    e6_decision_allocation.csv    # Experiment E6 allocation comparison log
    scheduler_benchmark.csv       # Experiment E7 real-time scheduler log
    e9_real_data_evaluation.csv   # Experiment E9 real hardware validation log
  plots/
    fig1_cost_breakdown.png       # Figure 1: Phase time breakdown across M1/M2
    fig2_fleet_scaling.png        # Figure 2: Latency & throughput scaling M=100..10,000
    fig3_coverage_e4.png          # Figure 3: Empirical CI coverage (SE_cluster vs SE_naive)
    fig4_decision_allocation_e6.png # Figure 4: Compute reduction (P0 to P5 vs f)
    fig5_scheduler_e7.png         # Figure 5: Fleet scheduler policy trade-offs (S0..S4)
    checkpoint_battery_bearing_rul.png # Checkpoint RUL trajectory bundles
```

---

### 3. Key Mathematical Formulations

#### Contribution C1: Decision-Focused Sequential Allocation
1. **Pilot Round:** Every component evaluates $N_{u0} = 4$ trajectories per state particle.
2. **Cluster-Robust Interval:**
   $$SE_{cluster} = \sqrt{\frac{\mathrm{Var}_j(p_j)}{N_x}}, \quad z_r = \Phi^{-1}\left(1 - \frac{\alpha}{2 R_{max}}\right)$$
3. **Stopping Rule:**
   $$\text{If } | \hat{P}_i - p^* | > z_r \cdot SE_{cluster} \implies \text{Resolved (Stop Sampling)}$$
4. **Budget Allocation for Undecided Set $U$:**
   $$\text{Required } N_{u, req} = \frac{\sigma_w^2}{N_x \left[ \left(\frac{|\hat{P}_i - p^*|}{z_r}\right)^2 - \frac{\sigma_b^2}{N_x} \right]}$$
   Sorted ascending by cost-to-resolve $C_i = c_u \cdot N_x \cdot N_{u, req}$ (greedy allocation).

#### Contribution C2: $N_x$ vs $N_u$ Nested Simulation Split
$$\text{Total Cost } = c_x N_x + c_u N_x N_u \implies N_u^* = \sqrt{\frac{c_x}{c_u} \cdot \frac{\sigma_w^2}{\sigma_b^2}}$$
Clamped to $[1, 128]$ and padded to multiples of 32 for warp-lane saturation under mapping M1.

---

### 4. Empirical Findings by Research Question

#### RQ1: Decision-Focused Allocation (Experiment E6)
* **Finding:** When $f = 10\%$ of components are near the boundary, proposed policy **P5 (C1 + C2)** requires only **$20.07$ million particle-steps**, compared to **$202.50$ million steps** for fixed $N_u = 50$ (P1), and **$81.00$ million steps** for uniform allocation (P0).
* **Gain:** **$10.1\times$ compute reduction** over fixed $N_u = 50$ and **$4.0\times$ compute reduction** over uniform allocation at identical decision accuracy.
* **Boundary Sensitivity:** At $f = 60\%$, compute reduction remains **$11.4\times$** over fixed $N_u = 50$ and **$4.6\times$** over uniform allocation.

#### RQ2: $N_x$ vs $N_u$ Budget Optimization (Experiment E5)
* **Finding:** Across all 4 physical families, empirical variance ratios $\frac{\sigma_w^2}{\sigma_b^2} \in [22.5, 30.0]$ and cost ratios $\frac{c_x}{c_u} \approx 1.33$ yield an optimal unpadded $N_u^* \approx 5\text{--}6$ trajectories.
* **Impact:** Fixing $N_u = 50$ (Oliva & Bertram style) spends roughly $8\times$ excess computation simulating redundant future noise paths rather than reducing state particle uncertainty.

#### RQ3: Cluster-Robust Uncertainty Quantification (Experiment E4)
* **Finding:** On fleets with large-sample reference ground truth ($N_x=5000, N_u=50$):
  * **Proposed $SE_{cluster}$:** **$80.0\%$** empirical coverage.
  * **Naive Binomial $SE_{naive}$:** **$63.0\%$** empirical coverage.
* **Impact:** Naive binomial standard errors ignore the shared initial state across future paths, severely understating uncertainty by $+17.0\%$ and causing premature stopping.

#### RQ4: Real-Time Deadline-Aware Scheduling (Experiment E7)
* **Finding:** Under strict real-time deadline $T = 0.5\text{ s}$ per cycle:
  * Policy **S0 (Full)**: **$100.0\%$ deadline miss rate** (fails completely).
  * Policy **S1 (Round-robin)**: $0\%$ miss rate, but introduces positive staleness ($0.33$ intervals).
  * Policy **S4 (Proposed)**: **$0.0\%$ deadline miss rate**, zero staleness, and requires only **$4.2$ mean $N_u$** per component.

#### RQ5: GPU Layouts & Warp Execution (Experiments E1 & E2)
* **Correctness (E1):** GPU vs CPU median RUL relative difference: **$0.71\%$** RMSE relative difference, **$97.0\%$** decision agreement, **$100.0\%$** FP32 vs FP64 decision agreement.
* **Mapping M1 vs M2 (E2):** M1 pads $N_u$ to multiples of 32 (achieving 62.5% warp efficiency at $N_u=20$, rising to 100% when $N_u \ge 32$). M2 achieves 100% warp efficiency across all particle sizes.
