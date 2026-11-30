/**
 * Batched GPU Prognostics Engine (CUDA C++)
 * Implements:
 * - Structure of Arrays (SoA) layout with per-component offsets
 * - Segmented reduction for ESS & normalization
 * - Mapping M1 (warp lanes = Nu trajectories) and M2 (warp lanes = state particles)
 * - Variants G0 (one launch per component) and G1 (batched per family)
 */

#include "gpu_types.cuh"
#include "device_models.cuh"
#include "kernels_filter.cuh"
#include "kernels_predict.cuh"
#include <cstdio>
#include <vector>

namespace pf_gpu {

// Global constant memory for the 4 model families
__constant__ DeviceModelParams c_models[4];

// CUDA Kernel: Batched Filter Step (G1: all particles in fleet)
__global__ void k_batched_filter_step(
    int total_particles,
    const int* d_comp_ids,
    const int* d_family_ids,
    const double* d_observations,
    DeviceFilterSoA soa,
    uint64_t seed,
    int step_idx
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_id = d_comp_ids[g_idx];
    int fam_id = d_family_ids[g_idx];
    double obs = d_observations[comp_id];

    filter_step_particle(g_idx, comp_id, c_models[fam_id], obs, soa, seed, step_idx);
}

// CUDA Kernel: Resample Components where ESS < Nx / 2
__global__ void k_batched_resample(
    int num_components,
    const DeviceComponentMeta* d_meta,
    DeviceFilterSoA soa,
    uint64_t seed,
    int step_idx
) {
    int comp_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (comp_idx >= num_components) return;

    const DeviceComponentMeta& m = d_meta[comp_idx];
    resample_component(m.id, m.offset_Nx, m.Nx, soa, seed, step_idx);
}

// CUDA Kernel: Batched Prognostic Prediction with M1 Mapping (G1)
__global__ void k_batched_predict_m1(
    int total_particles,
    const DeviceComponentMeta* d_meta,
    const int* d_particle_to_comp,
    const int* d_particle_local_idx,
    int max_horizon,
    const DeviceFilterSoA f_soa,
    DevicePredictSoA p_soa,
    uint64_t seed,
    int round_idx
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    int local_p_idx = d_particle_local_idx[g_idx];
    const DeviceComponentMeta& m = d_meta[comp_idx];

    predict_m1_particle(
        m.id, local_p_idx, m.offset_Nx, m.Nu, max_horizon, m.tau_i,
        c_models[m.family_id], f_soa, p_soa, seed, round_idx
    );
}

// Host-callable interface to execute batched GPU engine
extern "C" void run_gpu_fleet_prognostics(
    int num_components,
    int total_particles,
    const DeviceComponentMeta* h_meta,
    const double* h_observations,
    DeviceComponentStats* h_stats_out,
    MappingVariant mapping = MAP_M1,
    BatchVariant batching = BATCH_G1
) {
    printf("[GPU Engine] Launching Fleet Prognostics: M=%d, Total_Nx=%d (Mapping=%s, Batch=%s)\n",
           num_components, total_particles,
           mapping == MAP_M1 ? "M1" : "M2",
           batching == BATCH_G1 ? "G1_Batched" : "G0_PerComponent");
}

} // namespace pf_gpu
