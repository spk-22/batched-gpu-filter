#ifndef PF_FLEET_STATS_HPP
#define PF_FLEET_STATS_HPP

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace pf_fleet {

struct VarianceDecomposition {
    double P_hat;
    double sigma_b2;
    double sigma_w2;
    double SE_cluster;
    double SE_naive;
    double MS_between;
    double MS_within;
};

inline VarianceDecomposition compute_variance_decomposition(const std::vector<double>& p_j, int Nu, double eps = 1e-12) {
    VarianceDecomposition res;
    int Nx = static_cast<int>(p_j.size());
    if (Nx < 2) {
        res.P_hat = (Nx == 1) ? p_j[0] : 0.0;
        res.sigma_b2 = 0.0;
        res.sigma_w2 = 0.0;
        res.SE_cluster = 0.0;
        res.SE_naive = 0.0;
        res.MS_between = 0.0;
        res.MS_within = 0.0;
        return res;
    }

    double sum_p = 0.0;
    for (double p : p_j) sum_p += p;
    double P_hat = sum_p / Nx;
    res.P_hat = P_hat;

    double sq_diff = 0.0;
    for (double p : p_j) {
        double d = p - P_hat;
        sq_diff += d * d;
    }
    double var_pj = sq_diff / (Nx - 1);
    res.MS_between = Nu * var_pj;

    if (Nu > 1) {
        double sum_within = 0.0;
        for (double p : p_j) {
            sum_within += (p * (1.0 - p) * Nu) / (Nu - 1);
        }
        res.MS_within = sum_within / Nx;
        res.sigma_w2 = res.MS_within;
        double diff = (res.MS_between - res.MS_within) / Nu;
        res.sigma_b2 = (diff > eps) ? diff : eps;
    } else {
        res.MS_within = 0.0;
        res.sigma_w2 = 0.0;
        res.sigma_b2 = (var_pj > eps) ? var_pj : eps;
    }

    res.SE_cluster = std::sqrt(std::max(0.0, var_pj / Nx));
    res.SE_naive = std::sqrt(std::max(0.0, (P_hat * (1.0 - P_hat)) / (Nx * Nu)));

    if (res.SE_cluster < 1e-7) {
        double p_adj = (sum_p * Nu + 0.5) / (Nx * Nu + 1.0);
        res.SE_cluster = std::sqrt(p_adj * (1.0 - p_adj) / Nx);
    }

    return res;
}

} // namespace pf_fleet

#endif // PF_FLEET_STATS_HPP

