# Batched GPU Particle Filter for Multi-Family Fleet Prognostics

> **Status:** Preliminary research prototype — demo frozen at `demo-v3`.  
> Real Tesla T4 CUDA benchmarks and correctness check completed on Google Colab.  
> All TODO items from the original scorecard addressed — Colab T4 validation of new CUDA kernels pending.

---

## ⭐ Key Files (Start Here)

| File | Description |
|------|-------------|
| **[`Final_PF_Fleet_Colab_GPU_new_2.ipynb`](Final_PF_Fleet_Colab_GPU_new_2.ipynb)** | ✅ **Final Colab notebook** — 14 cells. Cells 1–13: compile `gpu_cuda_engine.cu` on Tesla T4, run E2 mapping/batching, E3 fleet scaling (M=100→10,000), E10 FP32 vs FP64, 10-repeat break-even, Cell 12 real CUDA vs CPU correctness (97% decision agreement). **Cell 14 (new):** true FP32 kernels, C1+C2 round-based sampler (E6), Nsight profiling. |
| **[`cuda_benchmarks_new_2.csv`](cuda_benchmarks_new_2.csv)** | ✅ **Final T4 benchmark CSV** — 88 rows, Tesla T4, `Nx=300, Nu=20, M2+G1`, fleet sizes 10→10,000, FP32 and FP64 precisions. |
| **[`colab/gpu_cuda_engine.cu`](colab/gpu_cuda_engine.cu)** | ✅ **Updated CUDA engine** — true FP32 templated kernels, C1+C2 round-based sampler (`k_predict_rounds_m1_t`), `--mode rounds`, `--fp32`, `--policy P5` flags, NVTX range markers. |

---

## Project Structure

```
batched-gpu-filter/
├── Final_PF_Fleet_Colab_GPU_new_2.ipynb  ← FINAL Colab notebook (Real T4, 14 cells)
├── cuda_benchmarks_new_2.csv             ← FINAL T4 benchmark data (88 rows)
│
├── colab/
│   ├── gpu_cuda_engine.cu                ← CUDA engine (nvcc -O3 -arch=sm_75)
│   ├── run_colab_updates.sh              ← Shell script for Cell 14 (rounds + FP32 + Nsight)
│   └── README_COLAB.md                   ← Upload & dataset guide
│
├── pf-fleet/
│   ├── fleet/                            ← Synthetic fleets (M=100..10,000)
│   │   └── fleet_generator.py
│   ├── cpu/pf_cpu_main.cpp               ← OpenMP CPU baseline
│   ├── gpu/
│   │   ├── gpu_sim_main.cpp              ← CPU-side GPU simulator (--mode rounds, --fp32)
│   │   ├── device_models.cuh             ← step_model_device_t, is_failed_device_t templates
│   │   └── gpu_sim.hpp                   ← run_fleet_fp32(), run_rounds() methods
│   ├── scheduler/fleet_scheduler.py      ← S0–S4 with S4 sub-pilot regime
│   ├── bench/
│   │   ├── e3_allcore_cpu_vs_gpu.csv     ← E3: 1-core/8-core OMP/T4 comparison
│   │   ├── e4_coverage_results.csv       ← E4: 3 coverage regimes (63/80/92%)
│   │   ├── e5_real_predictions.csv       ← E5: real SIR Nu* per family
│   │   ├── e6_real_predictions.csv       ← E6: round-sampler P0/P1/P4/P5 real SIR
│   │   ├── e7_s4_vs_s2_boundary.csv      ← E7: S4 vs S2 at M×T grid
│   │   └── e9_real_data_evaluation.csv   ← E9: 60-pt multi-cut LOUO-calibrated
│   ├── eval/eval_e4_coverage.py          ← E4 split-filter replicate runner
│   ├── bench/run_e9_multicut_leakfree.py ← E9 multi-cut leak-free runner
│   └── demo/
│       ├── app_presentation.py           ← 12-tab Streamlit + Plotly dashboard (incl. Tab 12 Fleet Planning)
│       └── dashboard_data.py             ← Cached loaders and provenance helpers
│
└── README.md                             ← This file
```

---

## Quickstart

### 1. Run on Google Colab (Real T4 GPU — Recommended)

Upload this repo to Google Drive, then in a new Colab cell:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir('/content/drive/MyDrive/pagp/batched-gpu-filter-main/batched-gpu-filter-main')
```

Then open `Final_PF_Fleet_Colab_GPU_new_2.ipynb` and run all 14 cells.  
*(Set Runtime → Hardware accelerator → T4 GPU first.)*

### 2. Launch the Verification Dashboard (Local)

```bash
pip install streamlit plotly pandas numpy
python -m streamlit run pf-fleet/demo/app_presentation.py
```

Then open **http://localhost:8501**.

### 3. Recompile CPU engines (Windows / MSYS2 g++)

```bash
g++ -O3 -std=c++17 -fopenmp pf-fleet/cpu/pf_cpu_main.cpp -o pf-fleet/cpu/pf_cpu.exe
g++ -O3 -std=c++17 -fopenmp -I pf-fleet/models -I pf-fleet/stats pf-fleet/gpu/gpu_sim_main.cpp -o pf-fleet/gpu/gpu_engine.exe
```

---

## Key Results

| Metric | Measured | Target | Status |
|--------|----------|--------|--------|
| Decision Agreement (Real T4 vs CPU, M=100) | **97.0%** | ≥ 95% | ✅ Met |
| RUL RMSE Relative Diff | **1.41%** | < 2% | ✅ Met |
| Median RUL Mean Rel Diff | **3.66%** (CPU sim FP32: 1.57%) | < 1% | ❌ Not met (disclosed) |
| Peak Throughput (M=10,000, M2+G1, FP64) | **442.6M steps/s** | ≥ 300M/s | ✅ Met |
| GPU vs All-Core CPU (M=1,000, 8-core OMP) | **35.7×** speedup | > 10× | ✅ Met |
| Break-Even Fleet Size (E2E, 2 vCPUs) | **~15–20 components** | ≤ 25 | ✅ Met |
| E5 Nu* (Real SIR, per family) | Battery=2, Bearing=11, Turbofan=1, CrackGrowth=1 | Measured | ✅ Met |
| E6 Round-Sampler Reduction (P5 vs P1, Real SIR) | **5.85×** step reduction | ≥ 3× | ✅ Met |
| E7 S4 vs S2 (All M×T, Real SIR) | S4 beats/matches S2 at all M∈{100,300,1000}×T∈{0.1–1.0s}, **0% miss** | 0% miss | ✅ Met |
| E4 CI Coverage — Split-Filter Replicate (K=10) | **92.0%** (single-chain: 80%, naive: 63%) | ≥ 95% nominal | ⚠️ Partial (near-nominal) |
| E9 Real Data (60-pt Multi-Cut, LOUO-calibrated) | RUL MAE=36.5 cycles, DecAcc=60% | Multi-cut + calib | ⚠️ Partial |
| True FP32 CUDA Kernels + C1+C2 Round Sampler | Implemented; CPU sim: 98% dec agreement | Benchmarked on T4 | 🔲 Colab T4 pending |

> All `Not met` and `Partial` results are reported honestly in the dashboard Scorecard tab.

---

## RNG Provenance (ID 77 Explained)

The GPU CUDA engine and CPU-executed GPU simulator share a **bit-identical** counter-based `DeviceRng` (`seed=42`).

| Binary | Seed | ID 77 P_hat |
|--------|------|------------|
| `pf_cpu.exe` local (comp.id-seeded) | 1337 + 77×10007 | 0.1308 |
| `pf_cpu_colab` on Colab (tid-seeded) | tid=1 | 0.0563 |
| `gpu_cuda_engine` / `gpu_engine.exe` | 42 | **0.0498** |
| Reference (Nx=20,000, Nu=100) | varied | 0.0764 ± 0.0021 |

---

## Git Tags

| Tag | Contents |
|-----|----------|
| `demo-v1` | Pre-demo freeze |
| `demo-v2` | ID77 histogram, T4 break-even, 7-tab dashboard |
| `demo-v3` | 11-tab Plotly dashboard + final Colab notebook + T4 benchmark CSV |
| `demo-v4` *(current)* | Round-based sampler C1+C2, true FP32, E4 split-filter, E7 boundary, E9 60-pt multi-cut, all-core CPU benchmark |

---

## Remaining Work (Colab T4)

- **Run Cell 14** in Colab: compile & execute true FP32 kernels + round-sampler E6 on real T4; collect Nsight profile
- **Bearing (IMS) model fix**: beta prior too low for sudden-surge failure (all cut points predict RUL=200)
- **Literature novelty check**

See **Tab 11 (Roadmap)** in the dashboard for the full status.
