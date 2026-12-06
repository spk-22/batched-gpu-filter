# Batched GPU Particle Filter for Heterogeneous Fleet Prognostics

> **Status:** Preliminary research prototype (`demo-v3`).  
> Real NVIDIA Tesla T4 CUDA benchmarks and E1 correctness (`M=100`) were executed on Google Colab (`CUDA 13.0`, `sm_75`). Adaptive sampling (`E6`) and scheduling (`E7`) are Python algorithm-level simulations.

---

## What This Project Does (In Plain English)

Imagine managing **100 to 10,000 industrial components** at once — **Batteries, Bearings, Turbofans, and Crack-Growth structures**. After every sensor update, you must answer one question for each component:

> **Keep it in service, or Replace it before it fails?**  
> *(Replace if $P(\text{RUL}_i \le \tau_i) > p^*$, where $p^* = 0.05$ is the risk threshold.)*

Standard **Particle Filters (PF)** answer this by simulating dozens of possible futures (`Nu = 50` trajectories) for every particle (`Nx = 300`) of every component. On a CPU, this is too slow for real-time deadlines — and even on a GPU, running `50` trajectories for components that are obviously healthy wastes most of the compute.

This project solves both problems with **three ideas**:
1. **Smart Two-Stage Sampling (`C1`):** Run a cheap **pilot** (`4` trajectories) for all components. Clearly safe or clearly failing components **stop early**; only **borderline** components near `p* = 0.05` get extra samples.
2. **Deadline-Aware Scheduler (`C2` — `S4`):** Given a wall-clock deadline `T` (e.g., `0.5s`), compute the total step budget and spend it on unresolved components.
3. **Batched GPU Engine (`C3` — `M2+G1`):**
   - **`M2` (Full Warp Use):** Pack **32 distinct state particles** per GPU warp (`100%` active lanes vs `62.5%` in `M1`).
   - **`G1` (Family Batching):** Launch **1 CUDA kernel per component family** (4 launches total) instead of 1 launch per component.

---

## Key Files (Start Here)

| File | Description |
|------|-------------|
| **[`Final_PF_Fleet_Colab_GPU_new_2.ipynb`](Final_PF_Fleet_Colab_GPU_new_2.ipynb)** | **Final Colab notebook** — compiles `gpu_cuda_engine.cu` on a real Tesla T4, runs E2 (`M1/M2 × G0/G1`), E3 scaling (`M=100→10,000`), E10 (`FP32` vs `FP64`), 10-repeat break-even (`M=10→50`), and **Cell 12 real CUDA vs CPU correctness**. |
| **[`cuda_benchmarks_new_2.csv`](cuda_benchmarks_new_2.csv)** | **Final T4 benchmark CSV** — 88 rows, Tesla T4, `Nx=300, Nu=20, M2+G1`, fleet sizes `10→10,000`, `FP32` & `FP64`, with `filter_sec`, `predict_sec`, `aggregate_sec`, `total_sec`, and `throughput`. |
| **[`METHODOLOGY_AND_RESULTS.md`](METHODOLOGY_AND_RESULTS.md)** | Plain-language overview of the methodology, flowchart, and all results. |
| **[`paper_report.txt`](paper_report.txt)** | Full academic-style report (Abstract, Intro, Literature Review, Methodology, Architecture, Results, Conclusion, References). |
| **[`pf-fleet/demo/app_presentation.py`](pf-fleet/demo/app_presentation.py)** | **11-tab interactive Streamlit + Plotly dashboard** with provenance badges, CI bars, live CPU/simulator runners, and CSV downloads. |

---

## Results Achieved

### 1. Real Tesla T4 GPU Performance (`Nx=300, Nu=20, M2+G1, FP64`)
- **Peak Throughput (`M=10,000`):** **442.6M particle-steps/s** (`7.261s`).
- **Best Layout (`M=1,000`):** `M2+G1` runs in **`0.940s` (`342.3M steps/s`)** — **3.6x** faster than `M1` and **3.6x–4.5x** faster than `G0`.
- **Stage Bottleneck:** Small fleets (`M=10`) are **filter-latency-bound** (`84%` filter), while large fleets (`M=10,000`) are **prediction-bound** (`81%` predict).
- **CPU vs. T4 Break-Even (2 Colab vCPUs vs. Tesla T4, 10 repeats):**
  - **End-to-End (includes startup + I/O):** Tie at `M=15` (`1.10x`), GPU ahead from **`M=20`** (`1.89x`) and `M=50` (`2.82x`).
  - **Compute-Only (excludes startup + I/O):** GPU ahead from **`M=10`** (`2.91x`).

### 2. Real T4 CUDA vs. CPU Correctness (`E1`, `M=100`, Cell 12)
| Metric | Measured | Target | Status |
|---|---:|---:|:---:|
| **Decision Agreement (`P_hat >= 0.05`)** | **97.0%** (`97/100`) | $\ge 95\%$ | **Met** |
| **RUL RMSE Relative Difference** | **1.41%** | $< 2.0\%$ | **Met** |
| **Median RUL Mean Relative Difference** | **3.66%** | $< 1.0\%$ | **Not met** |
| **Within `2 × SE_cluster`** | **82.0%** | $\ge 90\%$ | **Partial** |

> **RNG Provenance:** `gpu_cuda_engine.cu` and the CPU-executed simulator `gpu_sim_main.cpp` share a **bit-identical** counter-based `DeviceRng` (`seed=42`), which is why both produce `ID 77 = 0.0498`.

### 3. Adaptive Sampling (`E6`), Scheduling (`E7`), Validity (`E4`) & Real Data (`E9`)
- **E6 (`Python sim`, 10 seeds):** `P5` cuts particle-steps by **8.5x** (`f=0.1`), **5.7x** (`f=0.3`), and **3.8x** (`f=0.6`) vs. fixed `Nu=50` (`P1`) with overlapping 95% error CIs.
- **E7 (`Python sim`, 10 seeds):** At `M=100, T=0.5s`, `S4` achieves **0.0% deadline misses** and `1.34%` error using `9.25` trajectories (matching `S2` at `33.0`). At `M=1,000, T <= 0.25s`, `S4` misses **100%** of deadlines because its `54M`-step pilot exceeds the budget.
- **E4 (`M=100`):** Cluster `SE_cluster` improves 95% CI coverage from **63.0%** (naive) to **80.0%** (**+17.0 pp**), reflecting prediction-stage MC error only.
- **E9 (15 NASA/FEMTO units):** **4/4** Batteries correct (MAE `18.0` cycles), **6/15** overall at a single cut point (`True_RUL=50`); C-MAPSS Turbofan HI needs training-only calibration.

---

## Quickstart

### Run the 11-Tab Dashboard (Local)
```bash
pip install streamlit plotly pandas numpy
python -m streamlit run pf-fleet/demo/app_presentation.py
```
Then open **http://localhost:8501** (or double-click `demo_presentation.bat` on Windows).

### Run on Google Colab (Real T4 GPU)
Upload the repo to `MyDrive/batched_gpu_particle_filter/` and run [`Final_PF_Fleet_Colab_GPU_new_2.ipynb`](Final_PF_Fleet_Colab_GPU_new_2.ipynb) cells in order.

To regenerate synthetic fleet files (`M = 100..10,000`):
```bash
python pf-fleet/fleet/fleet_generator.py --sizes 100 300 1000 3000 10000
```

---

## Next Steps
1. Integrate the `C1+C2` round-based adaptive sampler into `gpu_cuda_engine.cu`.
2. Make `S4`'s pilot budget-aware and reuse prior-interval decisions for `M=1,000`.
3. Implement true `float` (`FP32`) CUDA state arrays, `D1–D5` divergence variants, Nsight profiling, and training-only C-MAPSS calibration.
