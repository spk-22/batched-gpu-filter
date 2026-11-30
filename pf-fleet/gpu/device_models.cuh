#ifndef PF_FLEET_DEVICE_MODELS_CUH
#define PF_FLEET_DEVICE_MODELS_CUH

#include "gpu_types.cuh"
#include <cmath>

#ifndef __device__
#define __device__ inline
#define __host__ inline
#define __constant__ const
#endif

namespace pf_gpu {

// Philox / LCG counter-based pseudo-random number generator for GPU
struct DeviceRng {
    uint64_t state;

    __device__ void init(uint64_t seed, int comp_id, int particle_idx, int traj_idx = 0, int step = 0) {
        // Compose 64-bit seed from (seed, component, particle, trajectory, step)
        uint64_t h = seed ^ (static_cast<uint64_t>(comp_id) * 0x9E3779B97F4A7C15ULL);
        h ^= (static_cast<uint64_t>(particle_idx) * 0xBF58476D1CE4E5B9ULL);
        h ^= (static_cast<uint64_t>(traj_idx) * 0x94D049BB133111EBULL);
        h ^= (static_cast<uint64_t>(step) * 0x517CC1B727220A95ULL);
        state = h;
    }

    __device__ uint32_t next_u32() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 32);
    }

    __device__ double uniform() {
        return (next_u32() + 1.0) * (1.0 / 4294967297.0);
    }

    __device__ void normal2(double& z0, double& z1) {
        double u1 = uniform();
        double u2 = uniform();
        double r = std::sqrt(-2.0 * std::log(u1 > 1e-15 ? u1 : 1e-15));
        double theta = 2.0 * 3.14159265358979323846 * u2;
        z0 = r * std::cos(theta);
        z1 = r * std::sin(theta);
    }
};

__device__ void step_model_device(int family_id, const double in_state[2], double out_state[2], 
                                  const double noise[2], double dt = 1.0) {
    if (family_id == FAMILY_BATTERY) {
        double cap = in_state[0];
        double rate = in_state[1];
        double alpha = 0.002;
        double new_rate = rate * (1.0 + alpha * dt) + noise[1];
        if (new_rate < 1e-6) new_rate = 1e-6;
        double new_cap = cap - rate * dt + noise[0];
        out_state[0] = new_cap;
        out_state[1] = new_rate;
    } else if (family_id == FAMILY_BEARING) {
        double h = in_state[0];
        double beta = in_state[1];
        double new_beta = beta + noise[1];
        double new_h = h * std::exp(beta * dt) + noise[0];
        if (new_h < 1e-4) new_h = 1e-4;
        out_state[0] = new_h;
        out_state[1] = new_beta;
    } else if (family_id == FAMILY_TURBOFAN) {
        double hi = in_state[0];
        double rate = in_state[1];
        double new_rate = rate * 1.001 + noise[1];
        if (new_rate < 1e-6) new_rate = 1e-6;
        double new_hi = hi - rate * dt + noise[0];
        out_state[0] = new_hi;
        out_state[1] = new_rate;
    } else { // FAMILY_CRACK
        double a = in_state[0];
        double sigma = in_state[1];
        double C = 1.5e-11;
        double m = 3.2;
        double Y = 1.12;
        double pi = 3.14159265358979323846;
        double a_safe = a > 1e-6 ? a : 1e-6;
        double delta_k = sigma * std::sqrt(pi * a_safe) * Y;
        if (delta_k < 0.1) delta_k = 0.1;
        double da = C * std::pow(delta_k, m) * dt + noise[0];
        if (da < 0.0) da = 0.0;
        out_state[0] = a + da;
        out_state[1] = sigma + noise[1];
    }
}

__device__ bool is_failed_device(int family_id, double state_val, double threshold) {
    if (family_id == FAMILY_BATTERY || family_id == FAMILY_TURBOFAN) {
        return state_val <= threshold;
    } else {
        return state_val >= threshold;
    }
}

} // namespace pf_gpu

#endif // PF_FLEET_DEVICE_MODELS_CUH
