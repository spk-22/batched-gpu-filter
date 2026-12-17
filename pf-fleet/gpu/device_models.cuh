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

    __device__ void normal2_f(float& z0, float& z1) {
        float u1 = static_cast<float>(uniform());
        float u2 = static_cast<float>(uniform());
        float r = std::sqrt(-2.0f * std::log(u1 > 1e-7f ? u1 : 1e-7f));
        float theta = 2.0f * 3.14159265358979323846f * u2;
        z0 = r * std::cos(theta);
        z1 = r * std::sin(theta);
    }
};

template <typename Real>
__device__ void step_model_device_t(int family_id, const Real in_state[2], Real out_state[2],
                                    const Real noise[2], Real dt = Real(1.0)) {
    if (family_id == FAMILY_BATTERY) {
        Real cap = in_state[0];
        Real rate = in_state[1];
        Real alpha = Real(0.002);
        Real new_rate = rate * (Real(1.0) + alpha * dt) + noise[1];
        if (new_rate < Real(1e-6)) new_rate = Real(1e-6);
        Real new_cap = cap - rate * dt + noise[0];
        out_state[0] = new_cap;
        out_state[1] = new_rate;
    } else if (family_id == FAMILY_BEARING) {
        Real h = in_state[0];
        Real beta = in_state[1];
        Real new_beta = beta + noise[1];
        Real new_h = h * std::exp(beta * dt) + noise[0];
        if (new_h < Real(1e-4)) new_h = Real(1e-4);
        out_state[0] = new_h;
        out_state[1] = new_beta;
    } else if (family_id == FAMILY_TURBOFAN) {
        Real hi = in_state[0];
        Real rate = in_state[1];
        Real new_rate = rate * Real(1.001) + noise[1];
        if (new_rate < Real(1e-6)) new_rate = Real(1e-6);
        Real new_hi = hi - rate * dt + noise[0];
        out_state[0] = new_hi;
        out_state[1] = new_rate;
    } else { // FAMILY_CRACK
        Real a = in_state[0];
        Real sigma = in_state[1];
        Real C = Real(1.5e-11);
        Real m = Real(3.2);
        Real Y = Real(1.12);
        Real pi = Real(3.14159265358979323846);
        Real a_safe = a > Real(1e-6) ? a : Real(1e-6);
        Real delta_k = sigma * std::sqrt(pi * a_safe) * Y;
        if (delta_k < Real(0.1)) delta_k = Real(0.1);
        Real da = C * std::pow(delta_k, m) * dt + noise[0];
        if (da < Real(0.0)) da = Real(0.0);
        out_state[0] = a + da;
        out_state[1] = sigma + noise[1];
    }
}

__device__ void step_model_device(int family_id, const double in_state[2], double out_state[2], 
                                  const double noise[2], double dt = 1.0) {
    step_model_device_t<double>(family_id, in_state, out_state, noise, dt);
}

template <typename Real>
__device__ bool is_failed_device_t(int family_id, Real state_val, Real threshold) {
    if (family_id == FAMILY_BATTERY || family_id == FAMILY_TURBOFAN) {
        return state_val <= threshold;
    } else {
        return state_val >= threshold;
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
