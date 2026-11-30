# Batched GPU Particle Filter for Multi-Family Fleet Prognostics

> **Status:** Preliminary research prototype — demo frozen at `demo-v3`.  
> Real Tesla T4 CUDA benchmarks and correctness check completed on Google Colab.

---

## ⭐ Key Files (Start Here)

| File | Description |
|------|-------------|
| **[`Final_PF_Fleet_Colab_GPU_new_2.ipynb`](Final_PF_Fleet_Colab_GPU_new_2.ipynb)** | ✅ **Final Colab notebook** — 13 cells, compiles `gpu_cuda_engine.cu` on a real Tesla T4, runs E2 mapping/batching comparison (M1/M2 × G0/G1), E3 fleet scaling (M=100→10,000), E10 FP32 vs FP64, 10-repeat break-even (M=10→50), and **Cell 12 real CUDA vs CPU correctness check** (97% decision agreement, 1.41% RMSE diff). |
| **[`cuda_benchmarks_new_2.csv`](cuda_benchmarks_new_2.csv)** | ✅ **Final T4 benchmark CSV** — 88 rows, Tesla T4, `Nx=300, Nu=20, M2+G1`, fleet sizes 10→10,000, FP32 and FP64 precisions, with `filter_sec`, `predict_sec`, `aggregate_sec`, `total_sec`, and `throughput`. |

---

## Project Structure

```
batched-gpu-filter/
├── Final_PF_Fleet_Colab_GPU_new_2.ipynb  ← FINAL Colab notebook (Real T4)
├── cuda_benchmarks_new_2.csv             ← FINAL T4 benchmark data (88 rows)
│
├── colab/
│   ├── gpu_cuda_engine.cu                ← CUDA engine (nvcc -O3 -arch=sm_75)
│   ├── PF_Fleet_Colab_GPU.ipynb          ← Earlier Colab notebook
│   ├── stats.hpp                         ← Stats header (auto-bundled)
│   └── README_COLAB.md                   ← Upload & dataset guide
│
├── new_colab/
│   └── Final_PF_Fleet_Colab_GPU_2.ipynb  ← Intermediate final notebook
│
├── pf-fleet/
│   ├── fleet/                            ← Synthetic fleets (M=100..10,000)
│   │   └── fleet_generator.py            ← Regenerate: --sizes 100 300 1000 3000 10000
│   ├── cpu/
│   │   ├── pf_cpu_main.cpp               ← OpenMP CPU baseline (B0/B1)
│   │   └── particle_filter.hpp
│   ├── gpu/
│   │   ├── gpu_sim_main.cpp              ← Bit-matched GPU simulator (CPU-executed)
│   │   └── gpu_types.cuh / device_models.cuh / gpu_sim.hpp
│   ├── stats/
│   │   ├── decision_sampler.py           ← C1+C2 adaptive sampler (Python)
│   │   └── variance_decomp.py
│   ├── scheduler/
│   │   └── fleet_scheduler.py            ← S0–S4 deadline-aware schedulers
│   ├── bench/
│   │   ├── e6_10seeds_summary.csv        ← E6 adaptive allocation (10 seeds)
│   │   ├── e7_10seeds_summary.csv        ← E7 scheduler M=100 (10 seeds)
│   │   ├── e7_m1000_per_seed.csv         ← E7 M=1000 deadline failure
│   │   ├── e9_real_data_evaluation.csv   ← E9 real 15-unit evaluation
│   │   ├── id77_50seeds.csv              ← ID 77 seed-sweep (50 seeds)
│   │   └── e5_nx_nu_tradeoff.csv
│   ├── demo/
│   │   ├── app_presentation.py           ← 11-tab Streamlit + Plotly dashboard
│   │   └── dashboard_data.py             ← Cached loaders and provenance helpers
│   └── plots/
│       └── generate_paper_figures.py
│
├── demo_presentation.bat                 ← Launch dashboard (Windows)
└── README.md                             ← This file
```

---

## Quickstart

### 1. Run on Google Colab (Real T4 GPU)

Upload the contents of this repo to `MyDrive/batched_gpu_particle_filter/` on Google Drive, then open:

```
Final_PF_Fleet_Colab_GPU_new_2.ipynb
```

Run cells in order. Cell 4 auto-detects GPU compute capability and compiles both the CUDA engine and the CPU baseline.

**Regenerate fleet files if missing:**
```bash
python pf-fleet/fleet/fleet_generator.py --sizes 100 300 1000 3000 10000
```

### 2. Launch the Verification Dashboard (Local)

```bat
demo_presentation.bat
```

Or directly:
```bash
pip install streamlit plotly pandas numpy
python -m streamlit run pf-fleet/demo/app_presentation.py
```

Then open **http://localhost:8501**.

---

## Key Results (Real Tesla T4, Colab `CUDA 13.0`, `sm_75`)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Decision Agreement (Real T4 vs CPU, M=100) | **97.0%** | ≥ 95% | ✅ Met |
| RUL RMSE Relative Diff | **1.41%** | < 2% | ✅ Met |
| Median RUL Mean Rel Diff | **3.66%** | < 1% | ❌ Not met (disclosed) |
| Peak Throughput (M=10,000, M2+G1, FP64) | **442.6M steps/s** | ≥ 300M/s | ✅ Met |
| Break-Even Fleet Size (E2E, 2 vCPUs) | **~15–20 components** | ≤ 25 | ✅ Met |
| Adaptive Sampling Reduction (E6, f=0.1) | **8.5×** steps | ≥ 3× | ✅ Met |
| S4 Scheduler at M=1,000 | 100% miss | < 5% miss | ❌ Not met (pilot budget issue) |
| E4 CI Coverage | 80% (63% naive) | 95% | ⚠️ Partial |

> All `Not met` and `Partial` results are reported honestly in the dashboard Scorecard tab.

---

## RNG Provenance (ID 77 Explained)

The GPU CUDA engine (`gpu_cuda_engine.cu`) and the CPU-executed GPU simulator (`gpu_sim_main.cpp`) share a **bit-identical** counter-based `DeviceRng` (same hash constants, `seed=42`). This is why both produce `ID 77 P_hat = 0.0498` — it is a deliberate bit-match, not a coincidence.

| Binary | Seed | ID 77 P_hat |
|--------|------|------------|
| `pf_cpu.exe` local (comp.id-seeded) | 1337 + 77×10007 | 0.1308 |
| `pf_cpu_colab` on Colab (tid-seeded) | tid=1 | 0.0563 |
| `gpu_cuda_engine` / `gpu_engine.exe` | 42 | **0.0498** |
| Reference (Nx=20,000, Nu=100) | varied | 0.0764 ± 0.0021 |

---

## Git Tags

| Tag | Commit | Contents |
|-----|--------|----------|
| `demo-v1` | `50fb55c` | Pre-demo freeze |
| `demo-v2` | `0c09935` | ID77 histogram, T4 break-even, 7-tab dashboard |
| `demo-v3` | latest | 11-tab Plotly dashboard + final Colab notebook + T4 benchmark CSV |

---

## Limitations & Next Steps

- **C1+C2 sampler not yet in CUDA** — E6/E7 are Python algorithm-level simulations
- **S4 fails at M=1,000** — pilot budget fix needed (budget-aware Nu0 + decision reuse)
- **True FP32** (`float` state arrays) not yet implemented — current `--fp32` only casts observations
- **E4 coverage 80%** — filter-stage variance not modelled in prediction-stage CIs
- **E9 preliminary** — 15 units, single cut point (True_RUL=50)
- Literature novelty check pending

See **Tab 11 (Roadmap)** in the dashboard for the full backlog.
