# Running the Project on Google Colab (Real NVIDIA CUDA GPU)

This folder (`colab/`) contains everything needed to compile and run the **real CUDA C++ GPU engine** on Google Colab (e.g., T4, L4, or A100 GPU) and compare it against the OpenMP CPU baseline.

---

## 1. What to Upload to Google Drive

Create a folder in your Google Drive, e.g.:
```text
MyDrive/batched_gpu_particle_filter/
```

Upload **only these 2 folders** (total ~58 MB):

1. **`colab/`** (this folder):
   - `gpu_cuda_engine.cu` — standalone CUDA C++ engine (`nvcc`-compilable, real `cudaMalloc` / `cudaMemcpy` / CUDA kernels / `cudaEvent_t` timing)
   - `PF_Fleet_Colab_GPU.ipynb` — Colab notebook to compile, benchmark, and plot GPU vs CPU results
   - `README_COLAB.md` — this guide

2. **`pf-fleet/`** (specifically these subfolders):
   - **`pf-fleet/fleet/`** — **All preprocessed fleet datasets** (`~57 MB` total):
     - `fleet_real.json` (68 KB) — 15 real physical NASA units (Batteries B0005–B0018, IMS Bearings, C-MAPSS Turbofans)
     - `fleet_100.json` (546 KB) — 100-component heterogeneous fleet
     - `fleet_300.json` (1.2 MB) — 300-component heterogeneous fleet
     - `fleet_1000.json` (4.0 MB) — 1,000-component heterogeneous fleet
     - `fleet_3000.json` (11.8 MB) — 3,000-component heterogeneous fleet
     - `fleet_10000.json` (39.5 MB) — 10,000-component heterogeneous fleet
   - **`pf-fleet/cpu/`** — `pf_cpu_main.cpp` and `particle_filter.hpp` (for compiling the CPU baseline on Colab)
   - **`pf-fleet/models/`** — `models.hpp` (required by `pf_cpu_main.cpp`)
   - *(Optional)* **`pf-fleet/stats/`** and **`pf-fleet/scheduler/`** — if you also want to run the Python `E4`/`E5`/`E6`/`E7` scripts on Colab.

### What datasets do you NOT need to upload?
You do **NOT** need to upload the giant raw NASA archives (`BatteryAgingARC-*.zip`, `IMS.7z`, `CMAPSSData.zip`, `mill.mat`) or `pf-fleet/data/processed/*.npz`, because all sensor histories, ground-truth RULs, thresholds, and parameters are already extracted into the `pf-fleet/fleet/*.json` files above.

To regenerate `fleet_3000.json` and `fleet_10000.json` locally from scratch (excluded from git via `.gitignore`):
```bash
python pf-fleet/fleet/fleet_generator.py --sizes 100 300 1000 3000 10000
```

---

## 2. Step-by-Step Instructions on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload `colab/PF_Fleet_Colab_GPU.ipynb` (or open it directly from Google Drive).
2. Enable GPU: **Runtime → Change runtime type → T4 GPU → Save**.
3. Run the cells in order:
   - **Cell 1:** Confirms `nvidia-smi` and `nvcc` are active.
   - **Cell 2:** Mounts Google Drive and changes into `/content/drive/MyDrive/batched_gpu_particle_filter`.
   - **Cell 3:** Compiles `colab/gpu_cuda_engine.cu` with `nvcc -O3 -std=c++17` (auto-detecting the GPU's `-arch=sm_XX`) and compiles `pf-fleet/cpu/pf_cpu_main.cpp`.
   - **Cell 4:** Runs **E2** (`M1` vs `M2`, `G0` vs `G1`) on `fleet_1000.json`.
   - **Cell 5:** Runs **E3** (`M = 100, 300, 1000, 3000, 10000`) on real CUDA GPU vs OpenMP CPU.
   - **Cell 6:** Runs **E9** (`fleet_real.json` real NASA units) on CUDA GPU.
   - **Cell 7:** Generates and saves `colab/fig_colab_gpu_vs_cpu.png` directly to your Google Drive.
