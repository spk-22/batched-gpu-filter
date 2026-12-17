/**
 * Batched GPU Prognostics Engine — Standalone CUDA C++ Implementation for Google Colab / NVIDIA GPUs
 *
 * Compile on Colab (T4 / L4 / A100):
 *   nvcc -O3 -std=c++17 gpu_cuda_engine.cu -o gpu_cuda_engine
 *
 * Run:
 *   ./gpu_cuda_engine --fleet ../pf-fleet/fleet/fleet_1000.json --Nx 300 --Nu 20 --mapping M1 --batch G1
 */

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define PF_NVTX_PUSH(name) nvtxRangePushA(name)
#define PF_NVTX_POP() nvtxRangePop()
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#define PF_NVTX_PUSH(name) nvtxRangePushA(name)
#define PF_NVTX_POP() nvtxRangePop()
#else
#define PF_NVTX_PUSH(name) ((void)0)
#define PF_NVTX_POP() ((void)0)
#endif
#else
#define PF_NVTX_PUSH(name) ((void)0)
#define PF_NVTX_POP() ((void)0)
#endif

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
        std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__          \
                  << " -> " << cudaGetErrorString(err__) << std::endl;        \
        std::exit(EXIT_FAILURE);                                              \
    }                                                                         \
} while (0)

namespace pf_cuda {

enum FamilyId {
    FAMILY_BATTERY = 0,
    FAMILY_BEARING = 1,
    FAMILY_TURBOFAN = 2,
    FAMILY_CRACK = 3
};

enum MappingVariant {
    MAP_M1 = 0, // Warp lanes = Nu trajectories of one state particle
    MAP_M2 = 1  // Warp lanes = distinct state particles (coalesced)
};

enum BatchVariant {
    BATCH_G0 = 0, // One kernel launch per component
    BATCH_G1 = 1  // Batched kernel launch across fleet
};

struct DeviceComponentMeta {
    int id;
    int family_id;
    int eval_time;
    int true_rul;
    int tau_i;
    double p_star;
    int offset_Nx;
    int Nx;
    int Nu;
    double initial_state[2];
    double process_noise_std[2];
    double measurement_noise_std;
    double threshold;
    int is_lower_threshold;
    double dt;
};

struct DeviceComponentStats {
    int id;
    double P_hat;
    double sigma_b2;
    double sigma_w2;
    double SE_cluster;
    double SE_naive;
    double median_rul;
    double rul_p05;
    double rul_p95;
    int decision;
};

struct DeviceRng {
    uint64_t state;

    __device__ __forceinline__ void init(uint64_t seed, int comp_id, int particle_idx, int traj_idx = 0, int step = 0) {
        uint64_t h = seed ^ (static_cast<uint64_t>(comp_id) * 0x9E3779B97F4A7C15ULL);
        h ^= (static_cast<uint64_t>(particle_idx) * 0xBF58476D1CE4E5B9ULL);
        h ^= (static_cast<uint64_t>(traj_idx) * 0x94D049BB133111EBULL);
        h ^= (static_cast<uint64_t>(step) * 0x517CC1B727220A95ULL);
        state = h;
    }

    __device__ __forceinline__ uint32_t next_u32() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 32);
    }

    __device__ __forceinline__ double uniform() {
        return (next_u32() + 1.0) * (1.0 / 4294967297.0);
    }

    __device__ __forceinline__ void normal2(double& z0, double& z1) {
        double u1 = uniform();
        double u2 = uniform();
        double r = sqrt(-2.0 * log(u1 > 1e-15 ? u1 : 1e-15));
        double theta = 2.0 * 3.14159265358979323846 * u2;
        z0 = r * cos(theta);
        z1 = r * sin(theta);
    }

    __device__ __forceinline__ void normal2_t(float& z0, float& z1) {
        float u1 = static_cast<float>(uniform());
        float u2 = static_cast<float>(uniform());
        float r = sqrtf(-2.0f * logf(u1 > 1e-7f ? u1 : 1e-7f));
        float theta = 2.0f * 3.14159265358979323846f * u2;
        z0 = r * cosf(theta);
        z1 = r * sinf(theta);
    }

    __device__ __forceinline__ void normal2_t(double& z0, double& z1) {
        normal2(z0, z1);
    }
};

template <typename Real>
__device__ __forceinline__ void step_model_device_t(
    int family_id, const Real in_state[2], Real out_state[2], const Real noise[2], Real dt
) {
    if (family_id == FAMILY_BATTERY) {
        Real cap = in_state[0];
        Real rate = in_state[1];
        Real new_rate = rate * (Real(1.0) + Real(0.002) * dt) + noise[1];
        if (new_rate < Real(1e-6)) new_rate = Real(1e-6);
        out_state[0] = cap - rate * dt + noise[0];
        out_state[1] = new_rate;
    } else if (family_id == FAMILY_BEARING) {
        Real h = in_state[0];
        Real beta = in_state[1];
        Real new_beta = beta + noise[1];
        Real new_h = h * exp(beta * dt) + noise[0];
        if (new_h < Real(1e-4)) new_h = Real(1e-4);
        out_state[0] = new_h;
        out_state[1] = new_beta;
    } else if (family_id == FAMILY_TURBOFAN) {
        Real hi = in_state[0];
        Real rate = in_state[1];
        Real new_rate = rate * Real(1.001) + noise[1];
        if (new_rate < Real(1e-6)) new_rate = Real(1e-6);
        out_state[0] = hi - rate * dt + noise[0];
        out_state[1] = new_rate;
    } else { // FAMILY_CRACK
        Real a = in_state[0];
        Real sigma = in_state[1];
        Real a_safe = a > Real(1e-6) ? a : Real(1e-6);
        Real delta_k = sigma * sqrt(Real(3.14159265358979323846) * a_safe) * Real(1.12);
        if (delta_k < Real(0.1)) delta_k = Real(0.1);
        Real da = Real(1.5e-11) * pow(delta_k, Real(3.2)) * dt + noise[0];
        if (da < Real(0.0)) da = Real(0.0);
        out_state[0] = a + da;
        out_state[1] = sigma + noise[1];
    }
}

__device__ __forceinline__ void step_model_device(
    int family_id, const double in_state[2], double out_state[2], const double noise[2], double dt
) {
    step_model_device_t<double>(family_id, in_state, out_state, noise, dt);
}

template <typename Real>
__device__ __forceinline__ bool is_failed_device_t(int family_id, Real state_val, Real threshold) {
    if (family_id == FAMILY_BATTERY || family_id == FAMILY_TURBOFAN) {
        return state_val <= threshold;
    }
    return state_val >= threshold;
}

__device__ __forceinline__ bool is_failed_device(int family_id, double state_val, double threshold) {
    return is_failed_device_t<double>(family_id, state_val, threshold);
}

// 1. Initialize particles on GPU
__global__ void k_init_particles(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    double* d_x0, double* d_x1, double* d_w,
    uint64_t seed
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = g_idx - m.offset_Nx;

    DeviceRng rng;
    rng.init(seed, m.id, local_j, 0, 0);
    double z0, z1;
    rng.normal2(z0, z1);

    d_x0[g_idx] = m.initial_state[0] + z0 * m.process_noise_std[0] * 3.0;
    d_x1[g_idx] = m.initial_state[1] + z1 * m.process_noise_std[1] * 3.0;
    d_w[g_idx] = 1.0 / m.Nx;
}

// 2a. Batched Filter Step (G1): one launch updates all active components at timestep `step`
__global__ void k_filter_step_batched(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const double* d_obs_flat,
    const int* d_obs_offsets,
    const int* d_obs_lengths,
    int step_idx,
    bool use_fp32,
    double* d_x0, double* d_x1, double* d_w,
    uint64_t seed
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    if (step_idx >= d_obs_lengths[comp_idx]) return;

    const DeviceComponentMeta& m = d_meta[comp_idx];
    double obs = d_obs_flat[d_obs_offsets[comp_idx] + step_idx];
    if (use_fp32) obs = static_cast<double>(static_cast<float>(obs));

    DeviceRng rng;
    rng.init(seed, m.id, g_idx, 0, step_idx);
    double z0, z1;
    rng.normal2(z0, z1);
    double noise[2] = { z0 * m.process_noise_std[0], z1 * m.process_noise_std[1] };

    double in_s[2] = { d_x0[g_idx], d_x1[g_idx] };
    double out_s[2];
    step_model_device(m.family_id, in_s, out_s, noise, m.dt);

    d_x0[g_idx] = out_s[0];
    d_x1[g_idx] = out_s[1];

    double diff = obs - out_s[0];
    double sig = m.measurement_noise_std;
    double inv_two_sig_sq = 1.0 / (2.0 * sig * sig);
    double norm_factor = 1.0 / (sqrt(2.0 * 3.14159265358979323846) * sig);
    double likelihood = norm_factor * exp(-(diff * diff) * inv_two_sig_sq) + 1e-300;
    d_w[g_idx] *= likelihood;
}

// 2b. Per-Component Filter Step (G0): launched separately per component
__global__ void k_filter_step_single(
    int comp_idx,
    const DeviceComponentMeta* d_meta,
    double obs,
    int step_idx,
    double* d_x0, double* d_x1, double* d_w,
    uint64_t seed
) {
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_j >= m.Nx) return;

    int g_idx = m.offset_Nx + local_j;
    DeviceRng rng;
    rng.init(seed, m.id, g_idx, 0, step_idx);
    double z0, z1;
    rng.normal2(z0, z1);
    double noise[2] = { z0 * m.process_noise_std[0], z1 * m.process_noise_std[1] };

    double in_s[2] = { d_x0[g_idx], d_x1[g_idx] };
    double out_s[2];
    step_model_device(m.family_id, in_s, out_s, noise, m.dt);

    d_x0[g_idx] = out_s[0];
    d_x1[g_idx] = out_s[1];

    double diff = obs - out_s[0];
    double sig = m.measurement_noise_std;
    double likelihood = (1.0 / (sqrt(2.0 * 3.14159265358979323846) * sig)) *
                        exp(-(diff * diff) / (2.0 * sig * sig)) + 1e-300;
    d_w[g_idx] *= likelihood;
}

// 3. Resample kernel (1 thread per component)
__global__ void k_resample_batched(
    int num_components,
    const DeviceComponentMeta* d_meta,
    const int* d_obs_lengths,
    int step_idx,
    double* d_x0, double* d_x1, double* d_w,
    double* d_scratch_x0, double* d_scratch_x1,
    uint64_t seed
) {
    int comp_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (comp_idx >= num_components) return;
    if (step_idx >= d_obs_lengths[comp_idx]) return;

    const DeviceComponentMeta& m = d_meta[comp_idx];
    int off = m.offset_Nx;
    int Nx = m.Nx;

    double sum_w = 0.0;
    for (int j = 0; j < Nx; ++j) sum_w += d_w[off + j];
    double inv_sum_w = 1.0 / (sum_w > 1e-300 ? sum_w : 1e-300);

    double sum_sq = 0.0;
    for (int j = 0; j < Nx; ++j) {
        d_w[off + j] *= inv_sum_w;
        double w = d_w[off + j];
        sum_sq += w * w;
    }
    double ess = 1.0 / (sum_sq > 1e-300 ? sum_sq : 1e-300);
    if (ess >= Nx * 0.5) return;

    DeviceRng rng;
    rng.init(seed, m.id, 0, 0, step_idx);
    double u0 = rng.uniform() / Nx;

    double cumsum = d_w[off];
    int idx = 0;
    for (int j = 0; j < Nx; ++j) {
        double target = u0 + static_cast<double>(j) / Nx;
        while (target > cumsum && idx < Nx - 1) {
            idx++;
            cumsum += d_w[off + idx];
        }
        d_scratch_x0[off + j] = d_x0[off + idx];
        d_scratch_x1[off + j] = d_x1[off + idx];
    }
    for (int j = 0; j < Nx; ++j) {
        d_x0[off + j] = d_scratch_x0[off + j];
        d_x1[off + j] = d_scratch_x1[off + j];
        d_w[off + j] = 1.0 / Nx;
    }
}

// 4a. Prediction Mapping M1: 1 warp (32 lanes) per state particle
// Warp lanes execute Nu future trajectories in parallel and reduce via __ballot_sync.
__global__ void k_predict_m1(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const double* d_x0, const double* d_x1,
    int max_horizon,
    int Nu,
    double* d_pj,
    int* d_ruls,
    uint64_t seed
) {
    int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane_id = threadIdx.x & 31;
    if (global_warp_id >= total_particles) return;

    int comp_idx = d_particle_to_comp[global_warp_id];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = global_warp_id - m.offset_Nx;

    double s0 = d_x0[global_warp_id];
    double s1 = d_x1[global_warp_id];

    int fail_total = 0;
    for (int k_base = 0; k_base < Nu; k_base += 32) {
        int k = k_base + lane_id;
        int failed = 0;
        if (k < Nu) {
            DeviceRng rng;
            rng.init(seed, m.id, local_j, k, 0);
            double s[2] = { s0, s1 };
            int rul = max_horizon;

            for (int h = 1; h <= max_horizon; ++h) {
                double z0, z1;
                rng.normal2(z0, z1);
                double noise[2] = { z0 * m.process_noise_std[0], z1 * m.process_noise_std[1] };
                double next_s[2];
                step_model_device(m.family_id, s, next_s, noise, m.dt);
                s[0] = next_s[0];
                s[1] = next_s[1];
                if (is_failed_device(m.family_id, s[0], m.threshold)) {
                    rul = h;
                    break;
                }
            }
            d_ruls[global_warp_id * Nu + k] = rul;
            failed = (rul <= m.tau_i) ? 1 : 0;
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, failed);
        fail_total += __popc(mask);
    }

    if (lane_id == 0) {
        d_pj[global_warp_id] = static_cast<double>(fail_total) / Nu;
    }
}

// 4b. Prediction Mapping M2: 1 thread per (particle, trajectory), coalesced across particles
__global__ void k_predict_m2(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const double* d_x0, const double* d_x1,
    int max_horizon,
    int Nu,
    int* d_ruls,
    uint64_t seed
) {
    long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total_trajs = static_cast<long long>(total_particles) * Nu;
    if (tid >= total_trajs) return;

    int k = static_cast<int>(tid / total_particles);
    int g_idx = static_cast<int>(tid % total_particles);

    int comp_idx = d_particle_to_comp[g_idx];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = g_idx - m.offset_Nx;

    DeviceRng rng;
    rng.init(seed, m.id, local_j, k, 0);
    double s[2] = { d_x0[g_idx], d_x1[g_idx] };
    int rul = max_horizon;

    for (int h = 1; h <= max_horizon; ++h) {
        double z0, z1;
        rng.normal2(z0, z1);
        double noise[2] = { z0 * m.process_noise_std[0], z1 * m.process_noise_std[1] };
        double next_s[2];
        step_model_device(m.family_id, s, next_s, noise, m.dt);
        s[0] = next_s[0];
        s[1] = next_s[1];
        if (is_failed_device(m.family_id, s[0], m.threshold)) {
            rul = h;
            break;
        }
    }
    d_ruls[g_idx * Nu + k] = rul;
}

__global__ void k_compute_pj_from_ruls(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    int Nu,
    const int* d_ruls,
    double* d_pj
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    int tau_i = d_meta[comp_idx].tau_i;
    int fails = 0;
    int base = g_idx * Nu;
    for (int k = 0; k < Nu; ++k) {
        if (d_ruls[base + k] <= tau_i) fails++;
    }
    d_pj[g_idx] = static_cast<double>(fails) / Nu;
}

// 5. Two-Stage ANOVA Aggregation per component on GPU
__global__ void k_aggregate_anova(
    int num_components,
    const DeviceComponentMeta* d_meta,
    const double* d_pj,
    DeviceComponentStats* d_stats
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= num_components) return;

    const DeviceComponentMeta& m = d_meta[c];
    int off = m.offset_Nx;
    int Nx = m.Nx;
    int Nu = m.Nu;

    double sum_p = 0.0;
    for (int j = 0; j < Nx; ++j) sum_p += d_pj[off + j];
    double P_hat = sum_p / Nx;

    double sq_diff = 0.0;
    for (int j = 0; j < Nx; ++j) {
        double d = d_pj[off + j] - P_hat;
        sq_diff += d * d;
    }
    double var_pj = (Nx > 1) ? (sq_diff / (Nx - 1)) : 0.0;
    double MS_between = Nu * var_pj;

    double MS_within = 0.0;
    if (Nu > 1) {
        double sum_w = 0.0;
        for (int j = 0; j < Nx; ++j) {
            double p = d_pj[off + j];
            sum_w += (p * (1.0 - p) * Nu) / (Nu - 1);
        }
        MS_within = sum_w / Nx;
    }

    double sigma_w2 = MS_within;
    double diff = (MS_between - MS_within) / (Nu > 1 ? Nu : 1);
    double sigma_b2 = (diff > 1e-12) ? diff : 1e-12;

    double SE_cluster = sqrt(var_pj / Nx > 0.0 ? var_pj / Nx : 0.0);
    double SE_naive = sqrt((P_hat * (1.0 - P_hat)) / (Nx * Nu) > 0.0 ? (P_hat * (1.0 - P_hat)) / (Nx * Nu) : 0.0);

    if (SE_cluster < 1e-7) {
        double p_adj = (sum_p + 0.5) / (Nx + 1.0);
        SE_cluster = sqrt(p_adj * (1.0 - p_adj) / Nx);
    }

    d_stats[c].id = m.id;
    d_stats[c].P_hat = P_hat;
    d_stats[c].sigma_b2 = sigma_b2;
    d_stats[c].sigma_w2 = sigma_w2;
    d_stats[c].SE_cluster = SE_cluster;
    d_stats[c].SE_naive = SE_naive;
    d_stats[c].decision = (P_hat > m.p_star) ? 1 : 0;
}

// =====================================================================
// True FP32 (float) & Round-Based Sampler Kernels
// =====================================================================
template <typename Real>
__global__ void k_init_particles_t(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    Real* d_x0, Real* d_x1, Real* d_w,
    uint64_t seed
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = g_idx - m.offset_Nx;

    DeviceRng rng;
    rng.init(seed, m.id, local_j, 0, 0);
    Real z0, z1;
    rng.normal2_t(z0, z1);

    d_x0[g_idx] = static_cast<Real>(m.initial_state[0]) + z0 * static_cast<Real>(m.process_noise_std[0]) * Real(3.0);
    d_x1[g_idx] = static_cast<Real>(m.initial_state[1]) + z1 * static_cast<Real>(m.process_noise_std[1]) * Real(3.0);
    d_w[g_idx] = Real(1.0) / static_cast<Real>(m.Nx);
}

template <typename Real>
__global__ void k_filter_step_batched_t(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const Real* d_obs_flat,
    const int* d_obs_offsets,
    const int* d_obs_lengths,
    int step_idx,
    Real* d_x0, Real* d_x1, Real* d_w,
    uint64_t seed
) {
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (g_idx >= total_particles) return;

    int comp_idx = d_particle_to_comp[g_idx];
    if (step_idx >= d_obs_lengths[comp_idx]) return;

    const DeviceComponentMeta& m = d_meta[comp_idx];
    Real obs = d_obs_flat[d_obs_offsets[comp_idx] + step_idx];

    DeviceRng rng;
    rng.init(seed, m.id, g_idx, 0, step_idx);
    Real z0, z1;
    rng.normal2_t(z0, z1);
    Real noise[2] = { z0 * static_cast<Real>(m.process_noise_std[0]), z1 * static_cast<Real>(m.process_noise_std[1]) };

    Real in_s[2] = { d_x0[g_idx], d_x1[g_idx] };
    Real out_s[2];
    step_model_device_t<Real>(m.family_id, in_s, out_s, noise, static_cast<Real>(m.dt));

    d_x0[g_idx] = out_s[0];
    d_x1[g_idx] = out_s[1];

    Real diff = obs - out_s[0];
    Real sig = static_cast<Real>(m.measurement_noise_std);
    Real inv_two_sig_sq = Real(1.0) / (Real(2.0) * sig * sig);
    Real norm_factor = Real(1.0) / (sqrt(Real(2.0) * Real(3.14159265358979323846)) * sig);
    Real eps = sizeof(Real) == 4 ? Real(1e-30f) : Real(1e-300);
    Real likelihood = norm_factor * exp(-(diff * diff) * inv_two_sig_sq) + eps;
    d_w[g_idx] *= likelihood;
}

template <typename Real>
__global__ void k_resample_batched_t(
    int num_components,
    const DeviceComponentMeta* d_meta,
    const int* d_obs_lengths,
    int step_idx,
    Real* d_x0, Real* d_x1, Real* d_w,
    Real* d_scratch_x0, Real* d_scratch_x1,
    uint64_t seed
) {
    int comp_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (comp_idx >= num_components) return;
    if (step_idx >= d_obs_lengths[comp_idx]) return;

    const DeviceComponentMeta& m = d_meta[comp_idx];
    int off = m.offset_Nx;
    int Nx = m.Nx;
    Real eps = sizeof(Real) == 4 ? Real(1e-30f) : Real(1e-300);

    Real sum_w = Real(0.0);
    for (int j = 0; j < Nx; ++j) sum_w += d_w[off + j];
    Real inv_sum_w = Real(1.0) / (sum_w > eps ? sum_w : eps);

    Real sum_sq = Real(0.0);
    for (int j = 0; j < Nx; ++j) {
        d_w[off + j] *= inv_sum_w;
        Real w = d_w[off + j];
        sum_sq += w * w;
    }
    Real ess = Real(1.0) / (sum_sq > eps ? sum_sq : eps);
    if (ess >= static_cast<Real>(Nx) * Real(0.5)) return;

    DeviceRng rng;
    rng.init(seed, m.id, 0, 0, step_idx);
    Real u0 = static_cast<Real>(rng.uniform()) / static_cast<Real>(Nx);

    Real cumsum = d_w[off];
    int idx = 0;
    for (int j = 0; j < Nx; ++j) {
        Real target = u0 + static_cast<Real>(j) / static_cast<Real>(Nx);
        while (target > cumsum && idx < Nx - 1) {
            idx++;
            cumsum += d_w[off + idx];
        }
        d_scratch_x0[off + j] = d_x0[off + idx];
        d_scratch_x1[off + j] = d_x1[off + idx];
    }
    for (int j = 0; j < Nx; ++j) {
        d_x0[off + j] = d_scratch_x0[off + j];
        d_x1[off + j] = d_scratch_x1[off + j];
        d_w[off + j] = Real(1.0) / static_cast<Real>(Nx);
    }
}

template <typename Real>
__global__ void k_predict_m1_t(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const Real* d_x0, const Real* d_x1,
    int max_horizon,
    int Nu,
    double* d_pj,
    int* d_ruls,
    uint64_t seed
) {
    int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane_id = threadIdx.x & 31;
    if (global_warp_id >= total_particles) return;

    int comp_idx = d_particle_to_comp[global_warp_id];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = global_warp_id - m.offset_Nx;

    Real s0 = d_x0[global_warp_id];
    Real s1 = d_x1[global_warp_id];
    Real pstd0 = static_cast<Real>(m.process_noise_std[0]);
    Real pstd1 = static_cast<Real>(m.process_noise_std[1]);
    Real dt = static_cast<Real>(m.dt);
    Real thresh = static_cast<Real>(m.threshold);

    int fail_total = 0;
    for (int k_base = 0; k_base < Nu; k_base += 32) {
        int k = k_base + lane_id;
        int failed = 0;
        if (k < Nu) {
            DeviceRng rng;
            rng.init(seed, m.id, local_j, k, 0);
            Real s[2] = { s0, s1 };
            int rul = max_horizon;
            for (int h = 1; h <= max_horizon; ++h) {
                Real z0, z1;
                rng.normal2_t(z0, z1);
                Real noise[2] = { z0 * pstd0, z1 * pstd1 };
                Real next_s[2];
                step_model_device_t<Real>(m.family_id, s, next_s, noise, dt);
                s[0] = next_s[0];
                s[1] = next_s[1];
                if (is_failed_device_t<Real>(m.family_id, s[0], thresh)) {
                    rul = h;
                    break;
                }
            }
            d_ruls[global_warp_id * Nu + k] = rul;
            failed = (rul <= m.tau_i) ? 1 : 0;
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, failed);
        fail_total += __popc(mask);
    }

    if (lane_id == 0) {
        d_pj[global_warp_id] = static_cast<double>(fail_total) / Nu;
    }
}

template <typename Real>
__global__ void k_predict_m2_t(
    int total_particles,
    const int* d_particle_to_comp,
    const DeviceComponentMeta* d_meta,
    const Real* d_x0, const Real* d_x1,
    int max_horizon,
    int Nu,
    int* d_ruls,
    uint64_t seed
) {
    long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    long long total_trajs = static_cast<long long>(total_particles) * Nu;
    if (tid >= total_trajs) return;

    int k = static_cast<int>(tid / total_particles);
    int g_idx = static_cast<int>(tid % total_particles);

    int comp_idx = d_particle_to_comp[g_idx];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = g_idx - m.offset_Nx;

    DeviceRng rng;
    rng.init(seed, m.id, local_j, k, 0);
    Real s[2] = { d_x0[g_idx], d_x1[g_idx] };
    Real pstd0 = static_cast<Real>(m.process_noise_std[0]);
    Real pstd1 = static_cast<Real>(m.process_noise_std[1]);
    Real dt = static_cast<Real>(m.dt);
    Real thresh = static_cast<Real>(m.threshold);
    int rul = max_horizon;

    for (int h = 1; h <= max_horizon; ++h) {
        Real z0, z1;
        rng.normal2_t(z0, z1);
        Real noise[2] = { z0 * pstd0, z1 * pstd1 };
        Real next_s[2];
        step_model_device_t<Real>(m.family_id, s, next_s, noise, dt);
        s[0] = next_s[0];
        s[1] = next_s[1];
        if (is_failed_device_t<Real>(m.family_id, s[0], thresh)) {
            rul = h;
            break;
        }
    }
    d_ruls[g_idx * Nu + k] = rul;
}

// Prefix-summed batched round kernel (C1+C2): 1 warp per active particle across all undecided components
template <typename Real>
__global__ void k_predict_rounds_m1_t(
    int total_active_particles,
    const int* d_active_particle_to_slot, // [total_active_particles] -> slot in active list
    const int* d_active_comp_ids,         // [num_active_comps]
    const int* d_active_particle_offsets, // [num_active_comps] prefix sum of Nx
    const int* d_active_nu_start,         // [num_active_comps]
    const int* d_active_nu_add,           // [num_active_comps]
    const DeviceComponentMeta* d_meta,
    const Real* d_x0, const Real* d_x1,
    int max_horizon,
    int* d_fail_counts,                   // [total_particles] accumulated across rounds
    double* d_pj,                         // [total_particles] updated failure rate
    unsigned long long* d_round_steps,    // [1] actual simulated steps
    uint64_t seed
) {
    int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane_id = threadIdx.x & 31;
    if (global_warp_id >= total_active_particles) return;

    int slot = d_active_particle_to_slot[global_warp_id];
    int comp_idx = d_active_comp_ids[slot];
    const DeviceComponentMeta& m = d_meta[comp_idx];
    int local_j = global_warp_id - d_active_particle_offsets[slot];
    int g_idx = m.offset_Nx + local_j;

    int nu_start = d_active_nu_start[slot];
    int nu_add = d_active_nu_add[slot];
    int nu_total = nu_start + nu_add;

    Real s0 = d_x0[g_idx];
    Real s1 = d_x1[g_idx];
    Real pstd0 = static_cast<Real>(m.process_noise_std[0]);
    Real pstd1 = static_cast<Real>(m.process_noise_std[1]);
    Real dt = static_cast<Real>(m.dt);
    Real thresh = static_cast<Real>(m.threshold);

    int fail_new = 0;
    unsigned long long lane_steps = 0;
    for (int dk_base = 0; dk_base < nu_add; dk_base += 32) {
        int dk = dk_base + lane_id;
        int failed = 0;
        if (dk < nu_add) {
            int k = nu_start + dk;
            DeviceRng rng;
            rng.init(seed, m.id, local_j, k, 0);
            Real s[2] = { s0, s1 };
            int rul = max_horizon;
            for (int h = 1; h <= max_horizon; ++h) {
                Real z0, z1;
                rng.normal2_t(z0, z1);
                Real noise[2] = { z0 * pstd0, z1 * pstd1 };
                Real next_s[2];
                step_model_device_t<Real>(m.family_id, s, next_s, noise, dt);
                s[0] = next_s[0];
                s[1] = next_s[1];
                if (is_failed_device_t<Real>(m.family_id, s[0], thresh)) {
                    rul = h;
                    break;
                }
            }
            lane_steps += static_cast<unsigned long long>(rul);
            failed = (rul <= m.tau_i) ? 1 : 0;
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, failed);
        fail_new += __popc(mask);
    }

    // Warp reduce lane_steps
    for (int offset = 16; offset > 0; offset >>= 1) {
        lane_steps += __shfl_down_sync(0xFFFFFFFFu, lane_steps, offset);
    }
    if (lane_id == 0) {
        int total_f = d_fail_counts[g_idx] + fail_new;
        d_fail_counts[g_idx] = total_f;
        d_pj[g_idx] = static_cast<double>(total_f) / nu_total;
        atomicAdd(d_round_steps, lane_steps);
    }
}

} // namespace pf_cuda

// Fleet JSON loader (supports both compact and pretty-printed JSON)
bool load_fleet(
    const std::string& path,
    std::vector<pf_cuda::DeviceComponentMeta>& meta,
    std::vector<std::vector<double>>& observations,
    int override_Nx, int override_Nu
) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open fleet file: " << path << std::endl;
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    size_t comp_pos = content.find("\"components\":");
    if (comp_pos == std::string::npos) return false;

    size_t cur = comp_pos;
    int curr_offset = 0;

    while (true) {
        size_t id_p = content.find("\"id\":", cur);
        if (id_p == std::string::npos) break;

        pf_cuda::DeviceComponentMeta m{};
        size_t id_val_start = id_p + 5;
        while (content[id_val_start] == ' ' || content[id_val_start] == '\t') id_val_start++;
        m.id = std::stoi(content.substr(id_val_start, content.find(",", id_val_start) - id_val_start));

        size_t fam_p = content.find("\"family_id\":", cur);
        m.family_id = std::stoi(content.substr(fam_p + 12, content.find(",", fam_p) - (fam_p + 12)));

        size_t eval_p = content.find("\"eval_time\":", cur);
        m.eval_time = std::stoi(content.substr(eval_p + 12, content.find(",", eval_p) - (eval_p + 12)));

        size_t rul_p = content.find("\"true_rul\":", cur);
        m.true_rul = std::stoi(content.substr(rul_p + 11, content.find(",", rul_p) - (rul_p + 11)));

        size_t tau_p = content.find("\"tau_i\":", cur);
        m.tau_i = std::stoi(content.substr(tau_p + 8, content.find(",", tau_p) - (tau_p + 8)));

        size_t ps_p = content.find("\"p_star\":", cur);
        m.p_star = std::stod(content.substr(ps_p + 9, content.find(",", ps_p) - (ps_p + 9)));

        size_t th_p = content.find("\"threshold\":", cur);
        m.threshold = std::stod(content.substr(th_p + 12, content.find(",", th_p) - (th_p + 12)));

        size_t lt_p = content.find("\"is_lower_threshold\":", cur);
        m.is_lower_threshold = (content.find("true", lt_p) < content.find(",", lt_p)) ? 1 : 0;

        size_t dt_p = content.find("\"dt\":", cur);
        m.dt = std::stod(content.substr(dt_p + 5, content.find(",", dt_p) - (dt_p + 5)));

        size_t mn_p = content.find("\"measurement_noise_std\":", cur);
        m.measurement_noise_std = std::stod(content.substr(mn_p + 24, content.find(",", mn_p) - (mn_p + 24)));

        size_t pn_key = content.find("\"process_noise_std\":", cur);
        size_t pn_bracket = content.find("[", pn_key);
        size_t pn_end = content.find("]", pn_bracket);
        std::string pn_str = content.substr(pn_bracket + 1, pn_end - (pn_bracket + 1));
        size_t c_pos = pn_str.find(",");
        m.process_noise_std[0] = std::stod(pn_str.substr(0, c_pos));
        m.process_noise_std[1] = std::stod(pn_str.substr(c_pos + 1));

        size_t is_key = content.find("\"initial_state\":", cur);
        size_t is_bracket = content.find("[", is_key);
        size_t is_end = content.find("]", is_bracket);
        std::string is_str = content.substr(is_bracket + 1, is_end - (is_bracket + 1));
        size_t ic_pos = is_str.find(",");
        m.initial_state[0] = std::stod(is_str.substr(0, ic_pos));
        m.initial_state[1] = std::stod(is_str.substr(ic_pos + 1));

        m.Nx = (override_Nx > 0) ? override_Nx : 300;
        m.Nu = (override_Nu > 0) ? override_Nu : 20;
        m.offset_Nx = curr_offset;
        curr_offset += m.Nx;

        size_t obs_key = content.find("\"observations\":", cur);
        size_t obs_bracket = content.find("[", obs_key);
        size_t obs_end = content.find("]", obs_bracket);
        std::string obs_str = content.substr(obs_bracket + 1, obs_end - (obs_bracket + 1));
        std::vector<double> obs_vec;
        size_t o_start = 0;
        while (o_start < obs_str.size()) {
            size_t next_comma = obs_str.find(",", o_start);
            if (next_comma == std::string::npos) next_comma = obs_str.size();
            std::string token = obs_str.substr(o_start, next_comma - o_start);
            size_t f_not = token.find_first_not_of(" \t\n\r");
            if (f_not != std::string::npos) {
                size_t l_not = token.find_last_not_of(" \t\n\r");
                obs_vec.push_back(std::stod(token.substr(f_not, l_not - f_not + 1)));
            }
            o_start = next_comma + 1;
        }

        meta.push_back(m);
        observations.push_back(obs_vec);
        cur = obs_end + 1;
    }

    return !meta.empty();
}

int main(int argc, char* argv[]) {
    std::string fleet_path = "fleet_100.json";
    int Nx = 300;
    int Nu = 20;
    int max_horizon = 200;
    bool fp32 = false;
    pf_cuda::MappingVariant mapping = pf_cuda::MAP_M1;
    pf_cuda::BatchVariant batching = pf_cuda::BATCH_G1;
    std::string out_path = "results_cuda.json";
    std::string csv_path = "cuda_benchmarks.csv";
    std::string mode = "fixed";
    std::string policy = "P5";
    long long budget = 60000000LL;
    int Nu0 = 4;
    int Rmax = 6;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fleet" && i + 1 < argc) fleet_path = argv[++i];
        else if (arg == "--Nx" && i + 1 < argc) Nx = std::stoi(argv[++i]);
        else if (arg == "--Nu" && i + 1 < argc) Nu = std::stoi(argv[++i]);
        else if (arg == "--horizon" && i + 1 < argc) max_horizon = std::stoi(argv[++i]);
        else if (arg == "--mapping" && i + 1 < argc) {
            std::string m = argv[++i];
            mapping = (m == "M2" || m == "m2") ? pf_cuda::MAP_M2 : pf_cuda::MAP_M1;
        }
        else if (arg == "--batch" && i + 1 < argc) {
            std::string b = argv[++i];
            batching = (b == "G0" || b == "g0") ? pf_cuda::BATCH_G0 : pf_cuda::BATCH_G1;
        }
        else if (arg == "--fp32") fp32 = true;
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--policy" && i + 1 < argc) policy = argv[++i];
        else if (arg == "--budget" && i + 1 < argc) budget = std::stoll(argv[++i]);
        else if (arg == "--Nu0" && i + 1 < argc) Nu0 = std::stoi(argv[++i]);
        else if (arg == "--Rmax" && i + 1 < argc) Rmax = std::stoi(argv[++i]);
        else if (arg == "--output" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "========================================================\n";
    std::cout << "Batched CUDA GPU Prognostics Engine (Real NVIDIA Hardware)\n";
    std::cout << "GPU Device : " << prop.name << " (" << prop.multiProcessorCount << " SMs)\n";
    std::cout << "Fleet file : " << fleet_path << "\n";
    std::cout << "Config     : Nx=" << Nx << ", Nu=" << Nu
              << ", Precision=" << (fp32 ? "FP32" : "FP64")
              << ", Mapping=" << (mapping == pf_cuda::MAP_M1 ? "M1" : "M2")
              << ", Batch=" << (batching == pf_cuda::BATCH_G1 ? "G1_Batched" : "G0_PerComp") << "\n";
    std::cout << "========================================================\n";

    std::vector<pf_cuda::DeviceComponentMeta> meta;
    std::vector<std::vector<double>> observations;
    if (!load_fleet(fleet_path, meta, observations, Nx, Nu)) {
        std::cerr << "Failed to load fleet from " << fleet_path << "\n";
        return 1;
    }

    int num_comps = static_cast<int>(meta.size());
    int total_particles = num_comps * Nx;
    std::cout << "Loaded " << num_comps << " components (" << total_particles << " total particles).\n";

    // Build host lookup tables
    std::vector<int> h_particle_to_comp(total_particles);
    std::vector<int> h_obs_offsets(num_comps);
    std::vector<int> h_obs_lengths(num_comps);
    std::vector<double> h_obs_flat;
    int max_steps = 0;

    for (int c = 0; c < num_comps; ++c) {
        for (int j = 0; j < Nx; ++j) {
            h_particle_to_comp[meta[c].offset_Nx + j] = c;
        }
        h_obs_offsets[c] = static_cast<int>(h_obs_flat.size());
        h_obs_lengths[c] = static_cast<int>(observations[c].size());
        max_steps = std::max(max_steps, h_obs_lengths[c]);
        h_obs_flat.insert(h_obs_flat.end(), observations[c].begin(), observations[c].end());
    }

    // Device allocations
    pf_cuda::DeviceComponentMeta* d_meta = nullptr;
    int *d_particle_to_comp = nullptr, *d_obs_offsets = nullptr, *d_obs_lengths = nullptr, *d_ruls = nullptr;
    double *d_obs_flat = nullptr, *d_x0 = nullptr, *d_x1 = nullptr, *d_w = nullptr;
    double *d_scratch_x0 = nullptr, *d_scratch_x1 = nullptr, *d_pj = nullptr;
    pf_cuda::DeviceComponentStats* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_meta, num_comps * sizeof(pf_cuda::DeviceComponentMeta)));
    CUDA_CHECK(cudaMalloc(&d_particle_to_comp, total_particles * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_obs_offsets, num_comps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_obs_lengths, num_comps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_obs_flat, std::max<size_t>(1, h_obs_flat.size()) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x0, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x1, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_w, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_scratch_x0, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_scratch_x1, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_pj, total_particles * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ruls, static_cast<size_t>(total_particles) * Nu * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_stats, num_comps * sizeof(pf_cuda::DeviceComponentStats)));

    CUDA_CHECK(cudaMemcpy(d_meta, meta.data(), num_comps * sizeof(pf_cuda::DeviceComponentMeta), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_particle_to_comp, h_particle_to_comp.data(), total_particles * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_obs_offsets, h_obs_offsets.data(), num_comps * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_obs_lengths, h_obs_lengths.data(), num_comps * sizeof(int), cudaMemcpyHostToDevice));
    if (!h_obs_flat.empty()) {
        CUDA_CHECK(cudaMemcpy(d_obs_flat, h_obs_flat.data(), h_obs_flat.size() * sizeof(double), cudaMemcpyHostToDevice));
    }

    cudaEvent_t ev_start, ev_after_filter, ev_after_predict, ev_after_agg;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_after_filter));
    CUDA_CHECK(cudaEventCreate(&ev_after_predict));
    CUDA_CHECK(cudaEventCreate(&ev_after_agg));

    int threads = 256;
    int blocks_particles = (total_particles + threads - 1) / threads;
    int blocks_comps = (num_comps + threads - 1) / threads;

    // True FP32 path: native 32-bit float arrays and kernels
    if (fp32 && mode == "fixed") {
        std::vector<float> h_obs_flat_f(h_obs_flat.size());
        for (size_t i = 0; i < h_obs_flat.size(); ++i) h_obs_flat_f[i] = static_cast<float>(h_obs_flat[i]);
        float *d_obs_f = nullptr, *d_x0_f = nullptr, *d_x1_f = nullptr, *d_w_f = nullptr, *d_scr0_f = nullptr, *d_scr1_f = nullptr;
        CUDA_CHECK(cudaMalloc(&d_obs_f, std::max<size_t>(1, h_obs_flat_f.size()) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x0_f, total_particles * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1_f, total_particles * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w_f, total_particles * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scr0_f, total_particles * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scr1_f, total_particles * sizeof(float)));
        if (!h_obs_flat_f.empty()) {
            CUDA_CHECK(cudaMemcpy(d_obs_f, h_obs_flat_f.data(), h_obs_flat_f.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        pf_cuda::k_init_particles_t<float><<<blocks_particles, threads>>>(
            total_particles, d_particle_to_comp, d_meta, d_x0_f, d_x1_f, d_w_f, seed
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev_start));
        PF_NVTX_PUSH("Filter_FP32");
        for (int step = 0; step < max_steps; ++step) {
            pf_cuda::k_filter_step_batched_t<float><<<blocks_particles, threads>>>(
                total_particles, d_particle_to_comp, d_meta,
                d_obs_f, d_obs_offsets, d_obs_lengths, step, d_x0_f, d_x1_f, d_w_f, seed
            );
            pf_cuda::k_resample_batched_t<float><<<blocks_comps, threads>>>(
                num_comps, d_meta, d_obs_lengths, step, d_x0_f, d_x1_f, d_w_f, d_scr0_f, d_scr1_f, seed
            );
        }
        PF_NVTX_POP();
        CUDA_CHECK(cudaEventRecord(ev_after_filter));

        PF_NVTX_PUSH("Predict_FP32");
        if (mapping == pf_cuda::MAP_M1) {
            int warps_per_block = threads / 32;
            int blocks_m1 = (total_particles + warps_per_block - 1) / warps_per_block;
            pf_cuda::k_predict_m1_t<float><<<blocks_m1, threads>>>(
                total_particles, d_particle_to_comp, d_meta, d_x0_f, d_x1_f, max_horizon, Nu, d_pj, d_ruls, seed
            );
        } else {
            long long total_trajs = static_cast<long long>(total_particles) * Nu;
            long long blocks_m2 = (total_trajs + threads - 1) / threads;
            pf_cuda::k_predict_m2_t<float><<<static_cast<int>(blocks_m2), threads>>>(
                total_particles, d_particle_to_comp, d_meta, d_x0_f, d_x1_f, max_horizon, Nu, d_ruls, seed
            );
            pf_cuda::k_compute_pj_from_ruls<<<blocks_particles, threads>>>(
                total_particles, d_particle_to_comp, d_meta, Nu, d_ruls, d_pj
            );
        }
        PF_NVTX_POP();
        CUDA_CHECK(cudaEventRecord(ev_after_predict));

        PF_NVTX_PUSH("Aggregate_FP32");
        pf_cuda::k_aggregate_anova<<<blocks_comps, threads>>>(num_comps, d_meta, d_pj, d_stats);
        PF_NVTX_POP();
        CUDA_CHECK(cudaEventRecord(ev_after_agg));
        CUDA_CHECK(cudaEventSynchronize(ev_after_agg));

        float ms_f = 0.0f, ms_p = 0.0f, ms_a = 0.0f, ms_t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_f, ev_start, ev_after_filter));
        CUDA_CHECK(cudaEventElapsedTime(&ms_p, ev_after_filter, ev_after_predict));
        CUDA_CHECK(cudaEventElapsedTime(&ms_a, ev_after_predict, ev_after_agg));
        CUDA_CHECK(cudaEventElapsedTime(&ms_t, ev_start, ev_after_agg));

        std::vector<pf_cuda::DeviceComponentStats> h_stats(num_comps);
        std::vector<int> h_ruls(static_cast<size_t>(total_particles) * Nu);
        CUDA_CHECK(cudaMemcpy(h_stats.data(), d_stats, num_comps * sizeof(pf_cuda::DeviceComponentStats), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ruls.data(), d_ruls, h_ruls.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int c = 0; c < num_comps; ++c) {
            size_t base = static_cast<size_t>(meta[c].offset_Nx) * Nu;
            size_t cnt = static_cast<size_t>(Nx) * Nu;
            std::vector<int> r_copy(h_ruls.begin() + base, h_ruls.begin() + base + cnt);
            std::sort(r_copy.begin(), r_copy.end());
            h_stats[c].median_rul = r_copy[cnt / 2];
            h_stats[c].rul_p05 = r_copy[static_cast<size_t>(cnt * 0.05)];
            h_stats[c].rul_p95 = r_copy[static_cast<size_t>(cnt * 0.95)];
        }
        int padded_Nu = ((Nu + 31) / 32) * 32;
        double warp_eff = (mapping == pf_cuda::MAP_M1) ? (static_cast<double>(Nu) / padded_Nu) : 1.0;
        long long filter_steps = 0;
        for (int c = 0; c < num_comps; ++c) filter_steps += static_cast<long long>(h_obs_lengths[c]) * Nx;
        long long predict_steps = static_cast<long long>(total_particles) * Nu * 45;
        double total_sec = ms_t / 1000.0;
        double throughput = (filter_steps + predict_steps) / (total_sec > 1e-9 ? total_sec : 1e-9);
        std::cout << "\nCUDA True-FP32 Execution Summary:\n"
                  << "  Total GPU Time : " << total_sec << " s (Filter " << ms_f/1000.0 << "s, Predict " << ms_p/1000.0 << "s)\n"
                  << "  Throughput     : " << throughput << " particle-steps/sec\n";

        std::ofstream out(out_path);
        out << "{\n  \"fleet_size\": " << num_comps << ",\n  \"gpu_device\": \"" << prop.name << "\",\n"
            << "  \"Nx\": " << Nx << ",\n  \"Nu\": " << Nu << ",\n"
            << "  \"mapping\": \"" << (mapping == pf_cuda::MAP_M1 ? "M1" : "M2") << "\",\n"
            << "  \"batching\": \"" << (batching == pf_cuda::BATCH_G1 ? "G1" : "G0") << "\",\n"
            << "  \"precision\": \"FP32_TRUE\",\n"
            << "  \"wall_time_sec\": " << total_sec << ",\n"
            << "  \"filter_time_sec\": " << ms_f / 1000.0 << ",\n"
            << "  \"predict_time_sec\": " << ms_p / 1000.0 << ",\n"
            << "  \"aggregate_time_sec\": " << ms_a / 1000.0 << ",\n"
            << "  \"warp_efficiency\": " << warp_eff << ",\n  \"results\": [\n";
        for (int i = 0; i < num_comps; ++i) {
            const auto& s = h_stats[i];
            out << "    {\"id\": " << s.id << ", \"P_hat\": " << s.P_hat << ", \"SE_cluster\": " << s.SE_cluster
                << ", \"SE_naive\": " << s.SE_naive << ", \"sigma_b2\": " << s.sigma_b2 << ", \"sigma_w2\": " << s.sigma_w2
                << ", \"median_rul\": " << s.median_rul << ", \"rul_p05\": " << s.rul_p05 << ", \"rul_p95\": " << s.rul_p95
                << ", \"decision\": " << s.decision << "}" << (i + 1 < num_comps ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();

        bool write_header = !std::ifstream(csv_path).good();
        std::ofstream csv(csv_path, std::ios::app);
        if (write_header) {
            csv << "fleet_size,gpu_device,Nx,Nu,mapping,batching,precision,filter_sec,predict_sec,aggregate_sec,total_sec,warp_efficiency,throughput\n";
        }
        csv << num_comps << ",\"" << prop.name << "\"," << Nx << "," << Nu << ","
            << (mapping == pf_cuda::MAP_M1 ? "M1" : "M2") << ","
            << (batching == pf_cuda::BATCH_G1 ? "G1" : "G0") << ",FP32_TRUE,"
            << ms_f / 1000.0 << "," << ms_p / 1000.0 << "," << ms_a / 1000.0 << ","
            << total_sec << "," << warp_eff << "," << throughput << "\n";
        csv.close();

        cudaFree(d_obs_f); cudaFree(d_x0_f); cudaFree(d_x1_f); cudaFree(d_w_f); cudaFree(d_scr0_f); cudaFree(d_scr1_f);
        cudaFree(d_meta); cudaFree(d_particle_to_comp); cudaFree(d_obs_offsets); cudaFree(d_obs_lengths);
        cudaFree(d_obs_flat); cudaFree(d_x0); cudaFree(d_x1); cudaFree(d_w); cudaFree(d_scratch_x0);
        cudaFree(d_scratch_x1); cudaFree(d_pj); cudaFree(d_ruls); cudaFree(d_stats);
        return 0;
    }

    // Round-based decision-focused sampler (C1+C2) on real GPU kernels
    if (mode == "rounds") {
        pf_cuda::k_init_particles<<<blocks_particles, threads>>>(
            total_particles, d_particle_to_comp, d_meta, d_x0, d_x1, d_w, seed
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_start));

        PF_NVTX_PUSH("Rounds_Filter");
        for (int step = 0; step < max_steps; ++step) {
            pf_cuda::k_filter_step_batched<<<blocks_particles, threads>>>(
                total_particles, d_particle_to_comp, d_meta,
                d_obs_flat, d_obs_offsets, d_obs_lengths,
                step, fp32, d_x0, d_x1, d_w, seed
            );
            pf_cuda::k_resample_batched<<<blocks_comps, threads>>>(
                num_comps, d_meta, d_obs_lengths, step,
                d_x0, d_x1, d_w, d_scratch_x0, d_scratch_x1, seed
            );
        }
        PF_NVTX_POP();
        CUDA_CHECK(cudaEventRecord(ev_after_filter));

        int *d_fail_counts = nullptr, *d_active_p2slot = nullptr, *d_active_comps = nullptr;
        int *d_active_poff = nullptr, *d_active_nustart = nullptr, *d_active_nuadd = nullptr;
        unsigned long long* d_round_steps = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fail_counts, total_particles * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_fail_counts, 0, total_particles * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active_p2slot, total_particles * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active_comps, num_comps * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active_poff, num_comps * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active_nustart, num_comps * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_active_nuadd, num_comps * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_round_steps, sizeof(unsigned long long)));

        std::vector<int> total_Nu(num_comps, 0);
        std::vector<int> is_decided(num_comps, 0);
        std::vector<double> h_pj(total_particles, 0.0);
        std::vector<pf_cuda::DeviceComponentStats> h_stats(num_comps);
        const double z_r = 2.63826;
        const int Nu_max_round = 64, Nu_max_total = 128, est_horizon = 45;
        long long budget_rem = budget;
        long long total_predict_steps = 0;

        auto launch_gpu_round = [&](const std::vector<int>& comp_ids, const std::vector<int>& nu_add) {
            int n_act = static_cast<int>(comp_ids.size());
            std::vector<int> h_poff(n_act), h_nustart(n_act), h_p2slot;
            int tot_act_p = 0;
            for (int s = 0; s < n_act; ++s) {
                int c = comp_ids[s];
                h_poff[s] = tot_act_p;
                h_nustart[s] = total_Nu[c];
                for (int j = 0; j < meta[c].Nx; ++j) h_p2slot.push_back(s);
                tot_act_p += meta[c].Nx;
            }
            CUDA_CHECK(cudaMemcpy(d_active_comps, comp_ids.data(), n_act * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_active_poff, h_poff.data(), n_act * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_active_nustart, h_nustart.data(), n_act * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_active_nuadd, nu_add.data(), n_act * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_active_p2slot, h_p2slot.data(), tot_act_p * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_round_steps, 0, sizeof(unsigned long long)));

            int warps_per_block = threads / 32;
            int blocks_r = (tot_act_p + warps_per_block - 1) / warps_per_block;
            pf_cuda::k_predict_rounds_m1_t<double><<<blocks_r, threads>>>(
                tot_act_p, d_active_p2slot, d_active_comps, d_active_poff,
                d_active_nustart, d_active_nuadd, d_meta, d_x0, d_x1, max_horizon,
                d_fail_counts, d_pj, d_round_steps, seed
            );
            unsigned long long h_rsteps = 0;
            CUDA_CHECK(cudaMemcpy(&h_rsteps, d_round_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_pj.data(), d_pj, total_particles * sizeof(double), cudaMemcpyDeviceToHost));
            for (int s = 0; s < n_act; ++s) total_Nu[comp_ids[s]] += nu_add[s];
            return static_cast<long long>(h_rsteps);
        };

        auto update_stats_host = [&](const std::vector<int>& comp_ids) {
            for (int c : comp_ids) {
                int off = meta[c].offset_Nx, cNx = meta[c].Nx, cNu = total_Nu[c];
                double sum_p = 0.0;
                for (int j = 0; j < cNx; ++j) sum_p += h_pj[off + j];
                double P_hat = sum_p / cNx;
                double sq = 0.0;
                for (int j = 0; j < cNx; ++j) { double d = h_pj[off + j] - P_hat; sq += d * d; }
                double var_pj = (cNx > 1) ? (sq / (cNx - 1)) : 0.0;
                double MS_b = cNu * var_pj;
                double MS_w = 0.0;
                if (cNu > 1) {
                    double sw = 0.0;
                    for (int j = 0; j < cNx; ++j) sw += (h_pj[off + j] * (1.0 - h_pj[off + j]) * cNu) / (cNu - 1);
                    MS_w = sw / cNx;
                }
                double sig_w2 = MS_w;
                double diff = (MS_b - MS_w) / (cNu > 1 ? cNu : 1);
                double sig_b2 = (diff > 1e-12) ? diff : 1e-12;
                double SE_c = std::sqrt(var_pj / cNx > 0.0 ? var_pj / cNx : 0.0);
                if (SE_c < 1e-7) {
                    double p_adj = (sum_p + 0.5) / (cNx + 1.0);
                    SE_c = std::sqrt(p_adj * (1.0 - p_adj) / cNx);
                }
                h_stats[c].id = meta[c].id;
                h_stats[c].P_hat = P_hat;
                h_stats[c].sigma_b2 = sig_b2;
                h_stats[c].sigma_w2 = sig_w2;
                h_stats[c].SE_cluster = SE_c;
                h_stats[c].decision = (P_hat > meta[c].p_star) ? 1 : 0;
                if (std::abs(P_hat - meta[c].p_star) > z_r * SE_c) is_decided[c] = 1;
            }
        };

        PF_NVTX_PUSH("Rounds_Predict");
        int nu_pilot = (policy == "P4" || policy == "P5") ? Nu0 : (policy == "P1" ? 50 : 20);
        std::vector<int> all_c(num_comps), p_nu(num_comps, nu_pilot);
        for (int c = 0; c < num_comps; ++c) all_c[c] = c;
        long long ps = launch_gpu_round(all_c, p_nu);
        total_predict_steps += ps;
        budget_rem -= ps;
        update_stats_host(all_c);

        if (policy == "P4" || policy == "P5") {
            for (int r = 1; r < Rmax && budget_rem > 0; ++r) {
                struct Cand { long long cost; int c; int extra_nu; };
                std::vector<Cand> cands;
                for (int c = 0; c < num_comps; ++c) {
                    if (is_decided[c] || total_Nu[c] >= Nu_max_total) continue;
                    int extra_nu = 16;
                    if (policy == "P5") {
                        double delta = std::max(1e-4, std::abs(h_stats[c].P_hat - meta[c].p_star));
                        double Vt = (delta / z_r) * (delta / z_r);
                        double vb = h_stats[c].sigma_b2 / meta[c].Nx;
                        if (vb >= Vt) extra_nu = Nu_max_round;
                        else {
                            double denom = meta[c].Nx * (Vt - vb);
                            extra_nu = (denom <= 1e-12) ? Nu_max_round : std::min(Nu_max_round, std::max(1, static_cast<int>(std::ceil(h_stats[c].sigma_w2 / denom))));
                        }
                    }
                    extra_nu = std::min(extra_nu, Nu_max_total - total_Nu[c]);
                    if (extra_nu > 0) cands.push_back({static_cast<long long>(meta[c].Nx) * extra_nu * est_horizon, c, extra_nu});
                }
                if (cands.empty()) break;
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.cost < b.cost; });
                std::vector<int> rc, rnu;
                for (const auto& cd : cands) {
                    if (budget_rem >= cd.cost) { budget_rem -= cd.cost; rc.push_back(cd.c); rnu.push_back(cd.extra_nu); }
                }
                if (rc.empty()) break;
                total_predict_steps += launch_gpu_round(rc, rnu);
                update_stats_host(rc);
            }
        }
        PF_NVTX_POP();
        CUDA_CHECK(cudaEventRecord(ev_after_predict));
        CUDA_CHECK(cudaEventSynchronize(ev_after_predict));

        float ms_f = 0.0f, ms_p = 0.0f, ms_t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_f, ev_start, ev_after_filter));
        CUDA_CHECK(cudaEventElapsedTime(&ms_p, ev_after_filter, ev_after_predict));
        CUDA_CHECK(cudaEventElapsedTime(&ms_t, ev_start, ev_after_predict));

        double sum_nu = 0.0;
        int dec_err = 0, undec = 0;
        for (int c = 0; c < num_comps; ++c) {
            sum_nu += total_Nu[c];
            if (!is_decided[c]) undec++;
            if (h_stats[c].decision != ((meta[c].true_rul <= meta[c].tau_i) ? 1 : 0)) dec_err++;
        }
        std::cout << "CUDA Rounds " << policy << " | PredictSteps=" << total_predict_steps
                  << " | MeanNu=" << sum_nu / num_comps << " | DecErr=" << 100.0 * dec_err / num_comps
                  << "% | Undec=" << 100.0 * undec / num_comps << "% | Time=" << ms_t / 1000.0 << "s\n";

        std::ofstream out(out_path);
        out << "{\n  \"mode\": \"rounds\",\n  \"policy\": \"" << policy << "\",\n  \"gpu_device\": \"" << prop.name << "\",\n"
            << "  \"fleet_size\": " << num_comps << ",\n  \"total_predict_steps\": " << total_predict_steps << ",\n"
            << "  \"filter_time_sec\": " << ms_f / 1000.0 << ",\n  \"predict_time_sec\": " << ms_p / 1000.0 << ",\n"
            << "  \"wall_time_sec\": " << ms_t / 1000.0 << ",\n  \"mean_nu\": " << sum_nu / num_comps << ",\n"
            << "  \"undecided_rate\": " << static_cast<double>(undec) / num_comps << ",\n"
            << "  \"decision_error_rate\": " << static_cast<double>(dec_err) / num_comps << ",\n  \"results\": [\n";
        for (int i = 0; i < num_comps; ++i) {
            const auto& s = h_stats[i];
            out << "    {\"id\": " << s.id << ", \"P_hat\": " << s.P_hat << ", \"SE_cluster\": " << s.SE_cluster
                << ", \"allocated_nu\": " << total_Nu[i] << ", \"decision\": " << s.decision << "}"
                << (i + 1 < num_comps ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();

        cudaFree(d_fail_counts); cudaFree(d_active_p2slot); cudaFree(d_active_comps);
        cudaFree(d_active_poff); cudaFree(d_active_nustart); cudaFree(d_active_nuadd); cudaFree(d_round_steps);
        cudaFree(d_meta); cudaFree(d_particle_to_comp); cudaFree(d_obs_offsets); cudaFree(d_obs_lengths);
        cudaFree(d_obs_flat); cudaFree(d_x0); cudaFree(d_x1); cudaFree(d_w); cudaFree(d_scratch_x0);
        cudaFree(d_scratch_x1); cudaFree(d_pj); cudaFree(d_ruls); cudaFree(d_stats);
        return 0;
    }

    pf_cuda::k_init_particles<<<blocks_particles, threads>>>(
        total_particles, d_particle_to_comp, d_meta, d_x0, d_x1, d_w, seed
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    // Begin timed GPU execution
    CUDA_CHECK(cudaEventRecord(ev_start));

    // Filter phase
    if (batching == pf_cuda::BATCH_G1) {
        for (int step = 0; step < max_steps; ++step) {
            pf_cuda::k_filter_step_batched<<<blocks_particles, threads>>>(
                total_particles, d_particle_to_comp, d_meta,
                d_obs_flat, d_obs_offsets, d_obs_lengths,
                step, fp32, d_x0, d_x1, d_w, seed
            );
            pf_cuda::k_resample_batched<<<blocks_comps, threads>>>(
                num_comps, d_meta, d_obs_lengths, step,
                d_x0, d_x1, d_w, d_scratch_x0, d_scratch_x1, seed
            );
        }
    } else {
        for (int c = 0; c < num_comps; ++c) {
            int blocks_c = (Nx + threads - 1) / threads;
            for (int step = 0; step < h_obs_lengths[c]; ++step) {
                double obs = observations[c][step];
                if (fp32) obs = static_cast<double>(static_cast<float>(obs));
                pf_cuda::k_filter_step_single<<<blocks_c, threads>>>(
                    c, d_meta, obs, step, d_x0, d_x1, d_w, seed
                );
            }
        }
        for (int step = 0; step < max_steps; ++step) {
            pf_cuda::k_resample_batched<<<blocks_comps, threads>>>(
                num_comps, d_meta, d_obs_lengths, step,
                d_x0, d_x1, d_w, d_scratch_x0, d_scratch_x1, seed
            );
        }
    }
    CUDA_CHECK(cudaEventRecord(ev_after_filter));

    // Predict phase
    if (mapping == pf_cuda::MAP_M1) {
        // 1 warp (32 threads) per particle -> 8 warps per 256-thread block
        int warps_per_block = threads / 32;
        int blocks_m1 = (total_particles + warps_per_block - 1) / warps_per_block;
        pf_cuda::k_predict_m1<<<blocks_m1, threads>>>(
            total_particles, d_particle_to_comp, d_meta, d_x0, d_x1,
            max_horizon, Nu, d_pj, d_ruls, seed
        );
    } else {
        long long total_trajs = static_cast<long long>(total_particles) * Nu;
        long long blocks_m2 = (total_trajs + threads - 1) / threads;
        pf_cuda::k_predict_m2<<<static_cast<int>(blocks_m2), threads>>>(
            total_particles, d_particle_to_comp, d_meta, d_x0, d_x1,
            max_horizon, Nu, d_ruls, seed
        );
        pf_cuda::k_compute_pj_from_ruls<<<blocks_particles, threads>>>(
            total_particles, d_particle_to_comp, d_meta, Nu, d_ruls, d_pj
        );
    }
    CUDA_CHECK(cudaEventRecord(ev_after_predict));

    // Aggregate phase
    pf_cuda::k_aggregate_anova<<<blocks_comps, threads>>>(num_comps, d_meta, d_pj, d_stats);
    CUDA_CHECK(cudaEventRecord(ev_after_agg));
    CUDA_CHECK(cudaEventSynchronize(ev_after_agg));

    float ms_filter = 0.0f, ms_predict = 0.0f, ms_agg = 0.0f, ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_filter, ev_start, ev_after_filter));
    CUDA_CHECK(cudaEventElapsedTime(&ms_predict, ev_after_filter, ev_after_predict));
    CUDA_CHECK(cudaEventElapsedTime(&ms_agg, ev_after_predict, ev_after_agg));
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev_start, ev_after_agg));

    std::vector<pf_cuda::DeviceComponentStats> h_stats(num_comps);
    std::vector<int> h_ruls(static_cast<size_t>(total_particles) * Nu);
    CUDA_CHECK(cudaMemcpy(h_stats.data(), d_stats, num_comps * sizeof(pf_cuda::DeviceComponentStats), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ruls.data(), d_ruls, h_ruls.size() * sizeof(int), cudaMemcpyDeviceToHost));

    // Host-side quantile extraction per component
    for (int c = 0; c < num_comps; ++c) {
        size_t base = static_cast<size_t>(meta[c].offset_Nx) * Nu;
        size_t cnt = static_cast<size_t>(Nx) * Nu;
        std::vector<int> r_copy(h_ruls.begin() + base, h_ruls.begin() + base + cnt);
        std::sort(r_copy.begin(), r_copy.end());
        h_stats[c].median_rul = r_copy[cnt / 2];
        h_stats[c].rul_p05 = r_copy[static_cast<size_t>(cnt * 0.05)];
        h_stats[c].rul_p95 = r_copy[static_cast<size_t>(cnt * 0.95)];
    }

    int padded_Nu = ((Nu + 31) / 32) * 32;
    double warp_eff = (mapping == pf_cuda::MAP_M1) ? (static_cast<double>(Nu) / padded_Nu) : 1.0;

    long long filter_steps = 0;
    for (int c = 0; c < num_comps; ++c) filter_steps += static_cast<long long>(h_obs_lengths[c]) * Nx;
    long long predict_steps = static_cast<long long>(total_particles) * Nu * 45;
    double total_sec = ms_total / 1000.0;
    double throughput = (filter_steps + predict_steps) / (total_sec > 1e-9 ? total_sec : 1e-9);

    std::cout << "\nCUDA Execution Summary:\n";
    std::cout << "  Total GPU Time         : " << total_sec << " s (" << ms_total << " ms)\n";
    std::cout << "    - Filter Time        : " << ms_filter / 1000.0 << " s\n";
    std::cout << "    - Predict Time       : " << ms_predict / 1000.0 << " s\n";
    std::cout << "    - Aggregate Time     : " << ms_agg / 1000.0 << " s\n";
    std::cout << "  Warp Efficiency (M1/M2): " << warp_eff * 100.0 << " %\n";
    std::cout << "  Throughput             : " << throughput << " particle-steps/sec\n";

    std::ofstream out(out_path);
    out << "{\n  \"fleet_size\": " << num_comps << ",\n";
    out << "  \"gpu_device\": \"" << prop.name << "\",\n";
    out << "  \"Nx\": " << Nx << ",\n";
    out << "  \"Nu\": " << Nu << ",\n";
    out << "  \"mapping\": \"" << (mapping == pf_cuda::MAP_M1 ? "M1" : "M2") << "\",\n";
    out << "  \"batching\": \"" << (batching == pf_cuda::BATCH_G1 ? "G1" : "G0") << "\",\n";
    out << "  \"precision\": \"" << (fp32 ? "FP32" : "FP64") << "\",\n";
    out << "  \"wall_time_sec\": " << total_sec << ",\n";
    out << "  \"filter_time_sec\": " << ms_filter / 1000.0 << ",\n";
    out << "  \"predict_time_sec\": " << ms_predict / 1000.0 << ",\n";
    out << "  \"aggregate_time_sec\": " << ms_agg / 1000.0 << ",\n";
    out << "  \"warp_efficiency\": " << warp_eff << ",\n";
    out << "  \"results\": [\n";
    for (int i = 0; i < num_comps; ++i) {
        const auto& s = h_stats[i];
        out << "    {\"id\": " << s.id
            << ", \"P_hat\": " << s.P_hat
            << ", \"SE_cluster\": " << s.SE_cluster
            << ", \"SE_naive\": " << s.SE_naive
            << ", \"sigma_b2\": " << s.sigma_b2
            << ", \"sigma_w2\": " << s.sigma_w2
            << ", \"median_rul\": " << s.median_rul
            << ", \"rul_p05\": " << s.rul_p05
            << ", \"rul_p95\": " << s.rul_p95
            << ", \"decision\": " << s.decision
            << "}" << (i + 1 < num_comps ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();

    bool write_header = !std::ifstream(csv_path).good();
    std::ofstream csv(csv_path, std::ios::app);
    if (write_header) {
        csv << "fleet_size,gpu_device,Nx,Nu,mapping,batching,precision,filter_sec,predict_sec,aggregate_sec,total_sec,warp_efficiency,throughput\n";
    }
    csv << num_comps << ",\"" << prop.name << "\"," << Nx << "," << Nu << ","
        << (mapping == pf_cuda::MAP_M1 ? "M1" : "M2") << ","
        << (batching == pf_cuda::BATCH_G1 ? "G1" : "G0") << ","
        << (fp32 ? "FP32" : "FP64") << ","
        << ms_filter / 1000.0 << "," << ms_predict / 1000.0 << "," << ms_agg / 1000.0 << ","
        << total_sec << "," << warp_eff << "," << throughput << "\n";
    csv.close();

    cudaFree(d_meta);
    cudaFree(d_particle_to_comp);
    cudaFree(d_obs_offsets);
    cudaFree(d_obs_lengths);
    cudaFree(d_obs_flat);
    cudaFree(d_x0);
    cudaFree(d_x1);
    cudaFree(d_w);
    cudaFree(d_scratch_x0);
    cudaFree(d_scratch_x1);
    cudaFree(d_pj);
    cudaFree(d_ruls);
    cudaFree(d_stats);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_after_filter);
    cudaEventDestroy(ev_after_predict);
    cudaEventDestroy(ev_after_agg);

    return 0;
}
