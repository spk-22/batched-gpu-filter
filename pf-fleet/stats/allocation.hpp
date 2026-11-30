#ifndef PF_FLEET_ALLOCATION_HPP
#define PF_FLEET_ALLOCATION_HPP

#include "stats.hpp"
#include <cmath>
#include <algorithm>

namespace pf_fleet {

struct OptimalBudget {
    int Nu_star;
    int Nx_star;
    bool is_state_limited;
};

// C2: Nu* = sqrt( (c_x / c_u) * (sigma_w^2 / sigma_b^2) )
inline int compute_optimal_nu(double sigma_b2, double sigma_w2, double c_x, double c_u, bool pad_to_32 = true) {
    if (sigma_b2 <= 1e-12) {
        return 64;
    }
    double ratio = (c_x / (c_u > 1e-12 ? c_u : 1e-12)) * (sigma_w2 / sigma_b2);
    int nu_star = static_cast<int>(std::round(std::sqrt(std::max(1.0, ratio))));
    if (nu_star < 1) nu_star = 1;
    if (nu_star > 128) nu_star = 128;

    if (pad_to_32 && nu_star > 1) {
        nu_star = ((nu_star + 31) / 32) * 32;
    }
    return nu_star;
}

// C2: Nx* = smallest value with sigma_b2 / Nx + sigma_w2 / (Nx * Nu*) <= SE_target^2
inline int compute_optimal_nx(double sigma_b2, double sigma_w2, int Nu_star, double SE_target, bool& is_state_limited) {
    double var_target = SE_target * SE_target;
    is_state_limited = (sigma_b2 > var_target * 100.0);

    double eff_var_per_p = sigma_b2 + (sigma_w2 / (Nu_star > 0 ? Nu_star : 1));
    int nx_star = static_cast<int>(std::ceil(eff_var_per_p / (var_target > 1e-9 ? var_target : 1e-9)));
    if (nx_star < 100) nx_star = 100;
    if (nx_star > 10000) nx_star = 10000;
    return nx_star;
}

// C1: Test if component is decided at significance level z_r
inline bool is_component_decided(double P_hat, double SE_cluster, double p_star, double z_r, int& out_decision) {
    double margin = z_r * SE_cluster;
    if (P_hat - margin > p_star) {
        out_decision = 1; // Replace
        return true;
    } else if (P_hat + margin < p_star) {
        out_decision = 0; // Keep
        return true;
    } else {
        out_decision = -1; // Undecided
        return false;
    }
}

// C1: Compute extra Nu needed so that z_r * SE <= |P_hat - p*|
inline int compute_extra_nu_needed(double P_hat, double sigma_b2, double sigma_w2, int Nx, 
                                   double p_star, double z_r, bool& out_state_limited) {
    double delta = std::abs(P_hat - p_star);
    if (delta < 1e-6) delta = 1e-4;

    double V_target = (delta / z_r) * (delta / z_r);
    double var_between_contrib = sigma_b2 / Nx;

    if (var_between_contrib >= V_target) {
        out_state_limited = true;
        return 64;
    }

    double denom = Nx * (V_target - var_between_contrib);
    if (denom <= 1e-12) {
        out_state_limited = true;
        return 64;
    }

    out_state_limited = false;
    int nu_req = static_cast<int>(std::ceil(sigma_w2 / denom));
    if (nu_req < 1) nu_req = 1;
    if (nu_req > 64) nu_req = 64;
    return nu_req;
}

} // namespace pf_fleet

#endif // PF_FLEET_ALLOCATION_HPP
