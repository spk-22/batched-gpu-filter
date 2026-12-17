#!/bin/bash
# Run on Google Colab (Tesla T4 / NVIDIA GPU) after compiling gpu_cuda_engine
set -e

nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo colab/gpu_cuda_engine.cu -o gpu_cuda_engine -lnvToolsExt || \
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo colab/gpu_cuda_engine.cu -o gpu_cuda_engine

echo "=== 1. True FP32 vs FP64 on Real GPU (M=1000, Nx=300, Nu=20, M2+G1) ==="
./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_1000.json --Nx 300 --Nu 20 --mapping M2 --batch G1 --output res_t4_fp64.json --csv cuda_benchmarks_updated.csv
./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_1000.json --Nx 300 --Nu 20 --mapping M2 --batch G1 --fp32 --output res_t4_fp32.json --csv cuda_benchmarks_updated.csv

echo "=== 2. Real CUDA Round-Based Sampler (E6: P1 vs P4 vs P5 on M=300) ==="
for pol in P0 P1 P4 P5; do
  ./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_300.json --mode rounds --policy $pol --budget 60000000 --Nx 300 --output res_t4_rounds_${pol}.json
done

echo "=== 3. Nsight Systems & Nsight Compute Profiling ==="
if command -v nsys >/dev/null 2>&1; then
  nsys profile -o pf_fleet_nsys --stats=true --force-overwrite=true \
    ./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_1000.json --Nx 300 --Nu 20 --mapping M2 --batch G1 --fp32 --output tmp_nsys.json
fi

if command -v ncu >/dev/null 2>&1; then
  ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,dram__bytes.sum.per_second \
    --target-processes all -o pf_fleet_ncu -f \
    ./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_100.json --Nx 300 --Nu 20 --mapping M1 --batch G1 --output tmp_ncu_m1.json
  ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active,smsp__thread_inst_executed_per_inst_executed.ratio,dram__bytes.sum.per_second \
    --target-processes all -o pf_fleet_ncu_m2 -f \
    ./gpu_cuda_engine --fleet pf-fleet/fleet/fleet_100.json --Nx 300 --Nu 20 --mapping M2 --batch G1 --output tmp_ncu_m2.json
fi
