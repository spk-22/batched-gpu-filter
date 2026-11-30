#ifndef PF_FLEET_KERNELS_FILTER_CUH
#define PF_FLEET_KERNELS_FILTER_CUH

#include "gpu_types.cuh"
#include "device_models.cuh"

namespace pf_gpu {

// Kernel: Propagate and Weight per particle
// Dispatched with threads over [Total_Nx]
__device__ void filter_step_particle(
    int global_idx,
    int comp_id,
    const DeviceModelParams& model,
    double observation,
    DeviceFilterSoA soa,
    uint64_t seed,
    int step_idx
) {
    DeviceRng rng;
    rng.init(seed, comp_id, global_idx, 0, step_idx);

    double z0, z1;
    rng.normal2(z0, z1);
    double noise[2] = { z0 * model.process_noise_std[0], z1 * model.process_noise_std[1] };

    double in_s[2] = { soa.state_x0[global_idx], soa.state_x1[global_idx] };
    double out_s[2];
    step_model_device(model.family_id, in_s, out_s, noise, model.dt);

    soa.state_x0[global_idx] = out_s[0];
    soa.state_x1[global_idx] = out_s[1];

    // Evaluate Gaussian likelihood
    double diff = observation - out_s[0];
    double sig = model.measurement_noise_std;
    double inv_two_sig_sq = 1.0 / (2.0 * sig * sig);
    double norm_factor = 1.0 / (std::sqrt(2.0 * 3.14159265358979323846) * sig);
    double likelihood = norm_factor * std::exp(- (diff * diff) * inv_two_sig_sq) + 1e-300;

    soa.weights[global_idx] *= likelihood;
}

// Systematic Resampling per component
__device__ void resample_component(
    int comp_id,
    int offset_Nx,
    int Nx,
    DeviceFilterSoA soa,
    uint64_t seed,
    int step_idx
) {
    // 1. Compute weight sum and ESS
    double sum_w = 0.0;
    for (int j = 0; j < Nx; ++j) {
        sum_w += soa.weights[offset_Nx + j];
    }
    double inv_sum_w = 1.0 / (sum_w > 1e-300 ? sum_w : 1e-300);

    double sum_sq_w = 0.0;
    for (int j = 0; j < Nx; ++j) {
        soa.weights[offset_Nx + j] *= inv_sum_w;
        double w = soa.weights[offset_Nx + j];
        sum_sq_w += w * w;
    }

    double ess = 1.0 / (sum_sq_w > 1e-300 ? sum_sq_w : 1e-300);
    soa.ess_out[comp_id] = ess;

    // Resample only if ESS falls below Nx / 2
    if (ess >= Nx / 2.0) {
        return;
    }

    DeviceRng rng;
    rng.init(seed, comp_id, 0, 0, step_idx);
    double u0 = rng.uniform() / Nx;

    double cumsum = soa.weights[offset_Nx];
    int idx = 0;

    for (int j = 0; j < Nx; ++j) {
        double target = u0 + static_cast<double>(j) / Nx;
        while (target > cumsum && idx < Nx - 1) {
            idx++;
            cumsum += soa.weights[offset_Nx + idx];
        }
        soa.scratch_x0[offset_Nx + j] = soa.state_x0[offset_Nx + idx];
        soa.scratch_x1[offset_Nx + j] = soa.state_x1[offset_Nx + idx];
    }

    // Write back and reset weights
    for (int j = 0; j < Nx; ++j) {
        soa.state_x0[offset_Nx + j] = soa.scratch_x0[offset_Nx + j];
        soa.state_x1[offset_Nx + j] = soa.scratch_x1[offset_Nx + j];
        soa.weights[offset_Nx + j] = 1.0 / Nx;
    }
}

} // namespace pf_gpu

#endif // PF_FLEET_KERNELS_FILTER_CUH
