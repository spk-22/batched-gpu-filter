#ifndef PF_FLEET_PARTICLE_FILTER_HPP
#define PF_FLEET_PARTICLE_FILTER_HPP

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include "../models/models.hpp"
#include "../stats/stats.hpp"

namespace pf_fleet {

struct ComponentPrognosticsResult {
    int id;
    int family_id;
    int eval_time;
    int true_rul;
    int tau_i;
    double p_star;
    double P_hat;
    double SE_cluster;
    double SE_naive;
    double sigma_b2;
    double sigma_w2;
    double median_rul;
    double rul_p05;
    double rul_p95;
    double filter_time_sec;
    double predict_time_sec;
    long long filter_particle_steps;
    long long predict_trajectory_steps;
};

class ParticleFilter {
public:
    int Nx;
    int Nu;
    ModelConfig model;
    std::vector<std::vector<double>> particles; // (Nx, 2)
    std::vector<double> weights;                // (Nx)

    ParticleFilter(int Nx, int Nu, const ModelConfig& model) 
        : Nx(Nx), Nu(Nu), model(model), particles(Nx, std::vector<double>(2)), weights(Nx, 1.0 / Nx) {}

    void init(const double init_state[2], std::mt19937_64& rng) {
        std::normal_distribution<double> dist0(0.0, model.process_noise_std[0] * 3.0);
        std::normal_distribution<double> dist1(0.0, model.process_noise_std[1] * 3.0);

        for (int j = 0; j < Nx; ++j) {
            particles[j][0] = init_state[0] + dist0(rng);
            particles[j][1] = init_state[1] + dist1(rng);
            weights[j] = 1.0 / Nx;
        }
    }

    void filter_step(double observation, std::mt19937_64& rng) {
        std::normal_distribution<double> dist_w0(0.0, model.process_noise_std[0]);
        std::normal_distribution<double> dist_w1(0.0, model.process_noise_std[1]);

        double sigma_meas = model.measurement_noise_std;
        double inv_two_sig_sq = 1.0 / (2.0 * sigma_meas * sigma_meas);
        double norm_factor = 1.0 / (std::sqrt(2.0 * 3.14159265358979323846) * sigma_meas);

        double sum_w = 0.0;
        for (int j = 0; j < Nx; ++j) {
            double noise[2] = { dist_w0(rng), dist_w1(rng) };
            double in_s[2] = { particles[j][0], particles[j][1] };
            double out_s[2];
            step_model(model.family_id, in_s, out_s, noise, model.dt);
            particles[j][0] = out_s[0];
            particles[j][1] = out_s[1];

            // Likelihood: obs - predicted_state[0]
            double diff = observation - out_s[0];
            double likelihood = norm_factor * std::exp(- (diff * diff) * inv_two_sig_sq) + 1e-300;
            weights[j] *= likelihood;
            sum_w += weights[j];
        }

        // Normalize weights and compute ESS
        double sum_sq_w = 0.0;
        for (int j = 0; j < Nx; ++j) {
            weights[j] /= sum_w;
            sum_sq_w += weights[j] * weights[j];
        }

        double ess = 1.0 / sum_sq_w;
        if (ess < Nx / 2.0) {
            systematic_resample(rng);
        }
    }

    void systematic_resample(std::mt19937_64& rng) {
        std::uniform_real_distribution<double> u_dist(0.0, 1.0 / Nx);
        double u0 = u_dist(rng);

        std::vector<std::vector<double>> new_particles(Nx, std::vector<double>(2));
        double cumsum = weights[0];
        int idx = 0;

        for (int j = 0; j < Nx; ++j) {
            double target = u0 + (double)j / Nx;
            while (target > cumsum && idx < Nx - 1) {
                idx++;
                cumsum += weights[idx];
            }
            new_particles[j][0] = particles[idx][0];
            new_particles[j][1] = particles[idx][1];
        }

        particles = std::move(new_particles);
        std::fill(weights.begin(), weights.end(), 1.0 / Nx);
    }

    ComponentPrognosticsResult predict(int comp_id, int eval_time, int true_rul, int tau_i, 
                                       double p_star, int max_horizon, std::mt19937_64& rng) {
        std::vector<double> p_j(Nx, 0.0);
        std::vector<double> all_ruls;
        all_ruls.reserve(Nx * Nu);

        long long total_traj_steps = 0;

        std::normal_distribution<double> dist_w0(0.0, model.process_noise_std[0]);
        std::normal_distribution<double> dist_w1(0.0, model.process_noise_std[1]);

        for (int j = 0; j < Nx; ++j) {
            int fail_count = 0;
            for (int k = 0; k < Nu; ++k) {
                double s[2] = { particles[j][0], particles[j][1] };
                int rul = max_horizon;
                for (int h = 1; h <= max_horizon; ++h) {
                    double noise[2] = { dist_w0(rng), dist_w1(rng) };
                    double next_s[2];
                    step_model(model.family_id, s, next_s, noise, model.dt);
                    s[0] = next_s[0];
                    s[1] = next_s[1];

                    if (is_failed(model.family_id, s[0], model.threshold)) {
                        rul = h;
                        total_traj_steps += h;
                        break;
                    }
                    if (h == max_horizon) {
                        total_traj_steps += max_horizon;
                    }
                }

                all_ruls.push_back(rul);
                if (rul <= tau_i) {
                    fail_count++;
                }
            }
            p_j[j] = (double)fail_count / Nu;
        }

        // Variance decomposition
        VarianceDecomposition vdec = compute_variance_decomposition(p_j, Nu);

        // Percentiles
        std::sort(all_ruls.begin(), all_ruls.end());
        int total_samples = static_cast<int>(all_ruls.size());
        double med_rul = all_ruls[total_samples / 2];
        double p05 = all_ruls[static_cast<int>(total_samples * 0.05)];
        double p95 = all_ruls[static_cast<int>(total_samples * 0.95)];

        ComponentPrognosticsResult res;
        res.id = comp_id;
        res.family_id = model.family_id;
        res.eval_time = eval_time;
        res.true_rul = true_rul;
        res.tau_i = tau_i;
        res.p_star = p_star;
        res.P_hat = vdec.P_hat;
        res.SE_cluster = vdec.SE_cluster;
        res.SE_naive = vdec.SE_naive;
        res.sigma_b2 = vdec.sigma_b2;
        res.sigma_w2 = vdec.sigma_w2;
        res.median_rul = med_rul;
        res.rul_p05 = p05;
        res.rul_p95 = p95;
        res.predict_trajectory_steps = total_traj_steps;
        return res;
    }
};

} // namespace pf_fleet

#endif // PF_FLEET_PARTICLE_FILTER_HPP

