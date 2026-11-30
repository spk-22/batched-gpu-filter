#ifndef PF_FLEET_MODELS_HPP
#define PF_FLEET_MODELS_HPP

#include <cmath>
#include <string>
#include <algorithm>

namespace pf_fleet {

enum FamilyId {
    FAMILY_BATTERY = 0,
    FAMILY_BEARING = 1,
    FAMILY_TURBOFAN = 2,
    FAMILY_CRACK = 3
};

struct ModelConfig {
    int family_id;
    double threshold;
    bool is_lower_threshold;
    double dt;
    double process_noise_std[2];
    double measurement_noise_std;
    double default_state[2];
};

inline ModelConfig get_default_model_config(int family_id) {
    ModelConfig cfg;
    cfg.family_id = family_id;
    if (family_id == FAMILY_BATTERY) {
        cfg.threshold = 1.40;
        cfg.is_lower_threshold = true;
        cfg.dt = 1.0;
        cfg.process_noise_std[0] = 0.002;
        cfg.process_noise_std[1] = 0.0001;
        cfg.measurement_noise_std = 0.015;
        cfg.default_state[0] = 1.85;
        cfg.default_state[1] = 0.0025;
    } else if (family_id == FAMILY_BEARING) {
        cfg.threshold = 0.35;
        cfg.is_lower_threshold = false;
        cfg.dt = 1.0;
        cfg.process_noise_std[0] = 0.001;
        cfg.process_noise_std[1] = 0.0002;
        cfg.measurement_noise_std = 0.010;
        cfg.default_state[0] = 0.065;
        cfg.default_state[1] = 0.018;
    } else if (family_id == FAMILY_TURBOFAN) {
        cfg.threshold = 0.0;
        cfg.is_lower_threshold = true;
        cfg.dt = 1.0;
        cfg.process_noise_std[0] = 0.001;
        cfg.process_noise_std[1] = 0.00005;
        cfg.measurement_noise_std = 0.020;
        cfg.default_state[0] = 1.0;
        cfg.default_state[1] = 0.004;
    } else { // FAMILY_CRACK
        cfg.threshold = 0.050;
        cfg.is_lower_threshold = false;
        cfg.dt = 100.0;
        cfg.process_noise_std[0] = 1e-5;
        cfg.process_noise_std[1] = 0.1;
        cfg.measurement_noise_std = 5e-4;
        cfg.default_state[0] = 0.005;
        cfg.default_state[1] = 120.0;
    }
    return cfg;
}

// Model transition step
inline void step_model(int family_id, const double in_state[2], double out_state[2], 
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
    } else if (family_id == FAMILY_CRACK) {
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

inline bool is_failed(int family_id, double state_val, double threshold) {
    if (family_id == FAMILY_BATTERY || family_id == FAMILY_TURBOFAN) {
        return state_val <= threshold;
    } else {
        return state_val >= threshold;
    }
}

} // namespace pf_fleet

#endif // PF_FLEET_MODELS_HPP

