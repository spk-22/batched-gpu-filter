# How Our System Works & What We Achieved

> **Note:** This is a preliminary research project (`demo-v3`). The GPU speed and accuracy tests ran on a real **NVIDIA Tesla T4 GPU** (Google Colab). The adaptive sampling and scheduler tests (`E6`, `E7`) are **Python simulations**.

---

## 1. The Problem
In a large fleet (100 to 10,000 components like batteries, bearings, and turbofans), we need to decide for each component: **Keep it** or **Replace it** before it fails.

- **Old way:** Run a fixed, large number of simulations (`50` future paths per particle) for **every** component. This wastes time on components that are obviously healthy or obviously failing.
- **Our goal:** Spend compute only where the decision is uncertain, and batch the work on a GPU so it finishes before a real-time deadline.

---

## 2. Our Methodology (3 Simple Ideas)

```mermaid
flowchart LR
    A["1. Run quick pilot (4 paths) for all components"] --> B{"Is decision clear?"}
    B -- "Yes (far from threshold)" --> C["Stop early: Keep or Replace"]
    B -- "No (near 5% risk limit)" --> D["2. Give extra paths from remaining budget"]
    D --> C
```

1. **Smart Sampling (`C1`):**
   - First, run a cheap **pilot** (`4` future paths) for every component.
   - Components that are clearly safe or clearly failing **stop immediately**.
   - Only **borderline** components (near the `5%` failure threshold) get extra simulation paths.

2. **Deadline Scheduler (`C2` — `S4`):**
   - Given a time limit (e.g., `0.5 seconds`), calculate how many total simulation steps fit in that time.
   - Run the pilot on all components, then give the leftover budget to the borderline ones.

3. **Fast GPU Engine (`C3` — `M2+G1`):**
   - **`M2` (Full Warp Use):** Instead of 1 particle per GPU warp (which leaves `38%` of GPU lanes idle), pack **32 different particles** into each warp (`100%` active lanes).
   - **`G1` (Family Batching):** Instead of launching the GPU separately for each component, launch **once per component family** (4 launches total).

---

## 3. Results Achieved

### A. Real GPU Speed & Break-Even (Tesla T4 vs. 2-vCPU Colab)
| Test | What We Measured | Result |
|---|---|---|
| **Peak GPU Speed (`M=10,000`)** | Throughput on Tesla T4 (`M2+G1`, `FP64`) | **442.6M steps/sec** (`7.26s`) |
| **Best Layout (`M=1,000`)** | `M2+G1` vs old `M1` / `G0` layouts | **0.940s** (`342.3M steps/s`) — **3.6x** faster than `M1` |
| **Break-Even Point** | When GPU beats CPU (`Nx=300, Nu=20`) | **15–20 components** (end-to-end); **`M=10`** (`2.91x`) compute-only |
| **Small vs. Large Fleets** | Where GPU spends time | Small fleets (`M=10`) are filter-bound (`84%`); large fleets (`M=10,000`) are prediction-bound (`81%`) |

### B. Real GPU vs. CPU Accuracy (`E1`, `M=100` components)
| Check | Result | Target | Status |
|---|---|---|---|
| **Keep/Replace Agreement** | **97.0%** (`97/100` match; 3 borderline flips: IDs `42, 77, 91`) | $\ge 95\%$ | **Met** |
| **RUL RMSE Difference** | **1.41%** | $< 2.0\%$ | **Met** |
| **Median RUL Difference** | **3.66%** (Battery median diff: `2` cycles) | $< 1.0\%$ | **Not met** |

### C. Smart Sampling & Scheduling (`E6`, `E7` — Python Simulation)
- **Less Compute (`E6`):** Concentrating on borderline components cut simulation steps by **8.5x** (when `10%` of fleet is borderline), **5.7x** (`30%`), and **3.8x** (`60%`) — **with the same decision accuracy** as running `50` paths everywhere.
- **Meeting Deadlines (`E7`):**
  - At **`M=100, T=0.5s`**: `S4` had **0% missed deadlines** and matched the uniform baseline's accuracy (`1.34%` vs `1.30%` error) using only `9.25` paths/component instead of `33`.
  - At **`M=1,000, T <= 0.25s`**: `S4` **missed 100% of deadlines** because the pilot alone (`54M` steps) was bigger than the time budget (`8.7M–21.7M` steps). *(Fix: scale pilot size to the budget.)*

### D. Confidence Intervals & Real Data (`E4`, `E9`)
- **Confidence Intervals (`E4`):** Our cluster-based error formula improved 95% CI coverage from **63% to 80%** (`+17%`), though it still under-covers in the middle range because it only counts prediction noise, not filter noise.
- **Real NASA/FEMTO Data (`E9`, 15 units):** Got **4/4** Batteries right (MAE `18` cycles) and **6/15** overall; Turbofan (`C-MAPSS`) needs proper training-only calibration.

---