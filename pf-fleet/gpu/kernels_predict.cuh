#ifndef PF_FLEET_KERNELS_PREDICT_CUH
#define PF_FLEET_KERNELS_PREDICT_CUH

#include "gpu_types.cuh"
#include "device_models.cuh"
#include <algorithm>
#include <vector>

namespace pf_gpu {

// Mapping M1: Warp lanes = Nu trajectories of one state particle
// State is loaded once per warp, threads loop to threshold or horizon with early exit.
__device__ void predict_m1_particle(
    int comp_id,
    int particle_idx,
    int global_particle_offset,
    int Nu,
    int max_horizon,
    int tau_i,
    const DeviceModelParams& model,
    const DeviceFilterSoA& f_soa,
    DevicePredictSoA& p_soa,
    uint64_t seed,
    int round_idx
) {
    int g_idx = global_particle_offset + particle_idx;
    double s_init[2] = { f_soa.state_x0[g_idx], f_soa.state_x1[g_idx] };

    int fail_count = 0;
    int ruls_base = g_idx * Nu;

    for (int k = 0; k < Nu; ++k) {
        DeviceRng rng;
        rng.init(seed, comp_id, particle_idx, k, round_idx);

        double s[2] = { s_init[0], s_init[1] };
        int rul = max_horizon;

        for (int h = 1; h <= max_horizon; ++h) {
            double z0, z1;
            rng.normal2(z0, z1);
            double noise[2] = { z0 * model.process_noise_std[0], z1 * model.process_noise_std[1] };

            double next_s[2];
            step_model_device(model.family_id, s, next_s, noise, model.dt);
            s[0] = next_s[0];
            s[1] = next_s[1];

            // Early exit as soon as threshold is breached
            if (is_failed_device(model.family_id, s[0], model.threshold)) {
                rul = h;
                break;
            }
        }

        p_soa.ruls[ruls_base + k] = rul;
        if (rul <= tau_i) {
            fail_count++;
        }
    }

    p_soa.p_j[g_idx] = static_cast<double>(fail_count) / Nu;
}

// Mapping M2: Warp lanes = different state particles
__device__ void predict_m2_particle_trajectory(
    int comp_id,
    int particle_idx,
    int global_particle_offset,
    int traj_idx,
    int max_horizon,
    int tau_i,
    const DeviceModelParams& model,
    const DeviceFilterSoA& f_soa,
    int* out_rul,
    uint64_t seed,
    int round_idx
) {
    int g_idx = global_particle_offset + particle_idx;
    double s[2] = { f_soa.state_x0[g_idx], f_soa.state_x1[g_idx] };

    DeviceRng rng;
    rng.init(seed, comp_id, particle_idx, traj_idx, round_idx);

    int rul = max_horizon;
    for (int h = 1; h <= max_horizon; ++h) {
        double z0, z1;
        rng.normal2(z0, z1);
        double noise[2] = { z0 * model.process_noise_std[0], z1 * model.process_noise_std[1] };

        double next_s[2];
        step_model_device(model.family_id, s, next_s, noise, model.dt);
        s[0] = next_s[0];
        s[1] = next_s[1];

        if (is_failed_device(model.family_id, s[0], model.threshold)) {
            rul = h;
            break;
        }
    }
    *out_rul = rul;
}

// Two-Stage ANOVA Aggregation per component
__device__ void aggregate_component_stats(
    int comp_id,
    int offset_Nx,
    int Nx,
    int Nu,
    double p_star,
    const DevicePredictSoA& p_soa,
    DeviceComponentStats& stats
) {
    double sum_p = 0.0;
    for (int j = 0; j < Nx; ++j) {
        sum_p += p_soa.p_j[offset_Nx + j];
    }
    double P_hat = sum_p / Nx;

    double sq_diff = 0.0;
    for (int j = 0; j < Nx; ++j) {
        double d = p_soa.p_j[offset_Nx + j] - P_hat;
        sq_diff += d * d;
    }
    double var_pj = (Nx > 1) ? (sq_diff / (Nx - 1)) : 0.0;
    double MS_between = Nu * var_pj;

    double MS_within = 0.0;
    if (Nu > 1) {
        double sum_within = 0.0;
        for (int j = 0; j < Nx; ++j) {
            double p = p_soa.p_j[offset_Nx + j];
            sum_within += (p * (1.0 - p) * Nu) / (Nu - 1);
        }
        MS_within = sum_within / Nx;
    }

    double sigma_w2 = MS_within;
    double diff = (MS_between - MS_within) / (Nu > 1 ? Nu : 1);
    double sigma_b2 = (diff > 1e-12) ? diff : 1e-12;

    double SE_cluster = std::sqrt(std::max(0.0, var_pj / Nx));
    double SE_naive = std::sqrt(std::max(0.0, (P_hat * (1.0 - P_hat)) / (Nx * Nu)));

    // Wilson-style continuity correction if variance collapsed to 0
    if (SE_cluster < 1e-7) {
        double p_adj = (sum_p * Nu + 0.5) / (Nx * Nu + 1.0);
        SE_cluster = std::sqrt(p_adj * (1.0 - p_adj) / Nx);
    }

    // RUL percentiles
    std::vector<int> ruls_copy;
    ruls_copy.reserve(Nx * Nu);
    int ruls_base = offset_Nx * Nu;
    for (int idx = 0; idx < Nx * Nu; ++idx) {
        ruls_copy.push_back(p_soa.ruls[ruls_base + idx]);
    }
    std::sort(ruls_copy.begin(), ruls_copy.end());

    int total_n = static_cast<int>(ruls_copy.size());
    double median_rul = total_n > 0 ? ruls_copy[total_n / 2] : 0.0;
    double rul_p05 = total_n > 0 ? ruls_copy[static_cast<int>(total_n * 0.05)] : 0.0;
    double rul_p95 = total_n > 0 ? ruls_copy[static_cast<int>(total_n * 0.95)] : 0.0;

    stats.id = comp_id;
    stats.P_hat = P_hat;
    stats.sigma_b2 = sigma_b2;
    stats.sigma_w2 = sigma_w2;
    stats.SE_cluster = SE_cluster;
    stats.SE_naive = SE_naive;
    stats.median_rul = median_rul;
    stats.rul_p05 = rul_p05;
    stats.rul_p95 = rul_p95;
    stats.decision = (P_hat > p_star) ? 1 : 0;
}

} // namespace pf_gpu

#endif // PF_FLEET_KERNELS_PREDICT_CUH
