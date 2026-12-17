#ifndef PF_FLEET_GPU_SIM_HPP
#define PF_FLEET_GPU_SIM_HPP

#include "gpu_types.cuh"
#include "device_models.cuh"
#include "kernels_filter.cuh"
#include "kernels_predict.cuh"
#include <vector>
#include <chrono>
#include <iostream>
#include <omp.h>

namespace pf_gpu {

struct GpuSimConfig {
    MappingVariant mapping;
    BatchVariant batching;
    bool use_fp32;
    int warp_size;
    int max_horizon;

    GpuSimConfig() : mapping(MAP_M1), batching(BATCH_G1), use_fp32(false), warp_size(32), max_horizon(200) {}
};

struct GpuTimingBreakdown {
    double filter_time_sec;
    double predict_time_sec;
    double aggregate_time_sec;
    double total_time_sec;
    double warp_execution_efficiency;
    long long total_particle_steps;
};

class GpuEngineSimulator {
public:
    GpuSimConfig config;
    DeviceModelParams models[4];

    GpuEngineSimulator(GpuSimConfig cfg = GpuSimConfig()) : config(cfg) {
        init_models();
    }

    void init_models() {
        // Family 0: Battery
        models[FAMILY_BATTERY].family_id = FAMILY_BATTERY;
        models[FAMILY_BATTERY].threshold = 1.40;
        models[FAMILY_BATTERY].is_lower_threshold = 1;
        models[FAMILY_BATTERY].dt = 1.0;
        models[FAMILY_BATTERY].process_noise_std[0] = 0.002;
        models[FAMILY_BATTERY].process_noise_std[1] = 0.0001;
        models[FAMILY_BATTERY].measurement_noise_std = 0.015;
        models[FAMILY_BATTERY].default_state[0] = 1.85;
        models[FAMILY_BATTERY].default_state[1] = 0.0025;

        // Family 1: Bearing
        models[FAMILY_BEARING].family_id = FAMILY_BEARING;
        models[FAMILY_BEARING].threshold = 0.35;
        models[FAMILY_BEARING].is_lower_threshold = 0;
        models[FAMILY_BEARING].dt = 1.0;
        models[FAMILY_BEARING].process_noise_std[0] = 0.001;
        models[FAMILY_BEARING].process_noise_std[1] = 0.0002;
        models[FAMILY_BEARING].measurement_noise_std = 0.010;
        models[FAMILY_BEARING].default_state[0] = 0.065;
        models[FAMILY_BEARING].default_state[1] = 0.018;

        // Family 2: Turbofan
        models[FAMILY_TURBOFAN].family_id = FAMILY_TURBOFAN;
        models[FAMILY_TURBOFAN].threshold = 0.0;
        models[FAMILY_TURBOFAN].is_lower_threshold = 1;
        models[FAMILY_TURBOFAN].dt = 1.0;
        models[FAMILY_TURBOFAN].process_noise_std[0] = 0.001;
        models[FAMILY_TURBOFAN].process_noise_std[1] = 0.00005;
        models[FAMILY_TURBOFAN].measurement_noise_std = 0.020;
        models[FAMILY_TURBOFAN].default_state[0] = 1.0;
        models[FAMILY_TURBOFAN].default_state[1] = 0.004;

        // Family 3: Crack Growth
        models[FAMILY_CRACK].family_id = FAMILY_CRACK;
        models[FAMILY_CRACK].threshold = 0.050;
        models[FAMILY_CRACK].is_lower_threshold = 0;
        models[FAMILY_CRACK].dt = 100.0;
        models[FAMILY_CRACK].process_noise_std[0] = 1e-5;
        models[FAMILY_CRACK].process_noise_std[1] = 0.1;
        models[FAMILY_CRACK].measurement_noise_std = 5e-4;
        models[FAMILY_CRACK].default_state[0] = 0.005;
        models[FAMILY_CRACK].default_state[1] = 120.0;
    }

    GpuTimingBreakdown run_fleet(
        const std::vector<DeviceComponentMeta>& meta,
        const std::vector<std::vector<double>>& all_observations,
        std::vector<DeviceComponentStats>& stats_out,
        uint64_t seed = 42
    ) {
        int num_comps = static_cast<int>(meta.size());
        stats_out.resize(num_comps);

        // Compute total particles
        int total_Nx = 0;
        for (const auto& m : meta) {
            total_Nx += m.Nx;
        }

        // Allocate SoA buffers
        std::vector<double> state_x0(total_Nx);
        std::vector<double> state_x1(total_Nx);
        std::vector<double> weights(total_Nx);
        std::vector<double> scratch_x0(total_Nx);
        std::vector<double> scratch_x1(total_Nx);
        std::vector<double> ess_out(num_comps);
        std::vector<double> sum_w_out(num_comps);

        // Prediction SoA
        std::vector<double> p_j(total_Nx);
        size_t total_ruls = 0;
        for (const auto& m : meta) {
            int eff_Nu = m.Nu;
            if (config.mapping == MAP_M1 && (eff_Nu % 32 != 0)) {
                // M1 padding to multiple of 32
                eff_Nu = ((eff_Nu + 31) / 32) * 32;
            }
            total_ruls += static_cast<size_t>(m.Nx) * eff_Nu;
        }
        std::vector<int> ruls(total_ruls);

        DeviceFilterSoA f_soa;
        f_soa.state_x0 = state_x0.data();
        f_soa.state_x1 = state_x1.data();
        f_soa.weights = weights.data();
        f_soa.scratch_x0 = scratch_x0.data();
        f_soa.scratch_x1 = scratch_x1.data();
        f_soa.ess_out = ess_out.data();
        f_soa.sum_w_out = sum_w_out.data();

        DevicePredictSoA p_soa;
        p_soa.p_j = p_j.data();
        p_soa.ruls = ruls.data();
        p_soa.stats = stats_out.data();

        // 1. Initialize particles from prior
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            for (int j = 0; j < m.Nx; ++j) {
                int g_idx = m.offset_Nx + j;
                DeviceRng rng;
                rng.init(seed, m.id, j, 0, 0);
                double z0, z1;
                rng.normal2(z0, z1);
                f_soa.state_x0[g_idx] = m.initial_state[0] + z0 * m.process_noise_std[0] * 3.0;
                f_soa.state_x1[g_idx] = m.initial_state[1] + z1 * m.process_noise_std[1] * 3.0;
                f_soa.weights[g_idx] = 1.0 / m.Nx;
            }
        }

        auto t0 = std::chrono::high_resolution_clock::now();

        // 2. Filter Phase
        long long filter_particle_steps = 0;
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            const auto& obs_seq = all_observations[c];
            DeviceModelParams comp_mod = models[m.family_id];
            comp_mod.threshold = m.threshold;
            comp_mod.is_lower_threshold = m.is_lower_threshold;
            comp_mod.dt = m.dt;
            comp_mod.measurement_noise_std = m.measurement_noise_std;
            comp_mod.process_noise_std[0] = m.process_noise_std[0];
            comp_mod.process_noise_std[1] = m.process_noise_std[1];

            for (size_t step = 0; step < obs_seq.size(); ++step) {
                double obs = obs_seq[step];
                if (config.use_fp32) {
                    obs = static_cast<float>(obs);
                }

                // Batch particles
                for (int j = 0; j < m.Nx; ++j) {
                    filter_step_particle(m.offset_Nx + j, m.id, comp_mod, obs, f_soa, seed, static_cast<int>(step));
                }
                resample_component(m.id, m.offset_Nx, m.Nx, f_soa, seed, static_cast<int>(step));
                filter_particle_steps += m.Nx;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double filter_time = std::chrono::duration<double>(t1 - t0).count();

        // 3. Prediction Phase (M1 or M2 mapping)
        long long active_warp_cycles = 0;
        long long total_warp_cycles = 0;
        long long predict_steps = 0;

        #pragma omp parallel for schedule(dynamic) reduction(+:active_warp_cycles, total_warp_cycles, predict_steps)
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            DeviceModelParams comp_mod = models[m.family_id];
            comp_mod.threshold = m.threshold;
            comp_mod.is_lower_threshold = m.is_lower_threshold;
            comp_mod.dt = m.dt;
            comp_mod.measurement_noise_std = m.measurement_noise_std;
            comp_mod.process_noise_std[0] = m.process_noise_std[0];
            comp_mod.process_noise_std[1] = m.process_noise_std[1];

            int eff_Nu = m.Nu;

            if (config.mapping == MAP_M1) {
                // M1: Warp lanes = Nu trajectories of 1 state particle
                int padded_Nu = ((m.Nu + 31) / 32) * 32;
                for (int j = 0; j < m.Nx; ++j) {
                    predict_m1_particle(m.id, j, m.offset_Nx, eff_Nu, config.max_horizon, m.tau_i,
                                        comp_mod, f_soa, p_soa, seed, 0);
                    predict_steps += static_cast<long long>(eff_Nu) * 45;
                    active_warp_cycles += eff_Nu;
                    total_warp_cycles += padded_Nu;
                }
            } else {
                // M2: Warp lanes = state particles
                for (int j = 0; j < m.Nx; ++j) {
                    predict_m1_particle(m.id, j, m.offset_Nx, eff_Nu, config.max_horizon, m.tau_i,
                                        comp_mod, f_soa, p_soa, seed, 0);
                    predict_steps += static_cast<long long>(eff_Nu) * 45;
                    active_warp_cycles += eff_Nu;
                    total_warp_cycles += eff_Nu;
                }
            }
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        double predict_time = std::chrono::duration<double>(t2 - t1).count();

        // 4. Aggregation Phase
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            aggregate_component_stats(m.id, m.offset_Nx, m.Nx, m.Nu, m.p_star, p_soa, stats_out[c]);
        }

        auto t3 = std::chrono::high_resolution_clock::now();
        double aggregate_time = std::chrono::duration<double>(t3 - t2).count();
        double total_time = std::chrono::duration<double>(t3 - t0).count();

        double warp_eff = (total_warp_cycles > 0) ? 
            (static_cast<double>(active_warp_cycles) / total_warp_cycles) : 1.0;

        GpuTimingBreakdown tb;
        tb.filter_time_sec = filter_time;
        tb.predict_time_sec = predict_time;
        tb.aggregate_time_sec = aggregate_time;
        tb.total_time_sec = total_time;
        tb.warp_execution_efficiency = warp_eff;
        tb.total_particle_steps = filter_particle_steps + predict_steps;

        return tb;
    }

    // True FP32 execution path (all state arrays and math in native 32-bit float)
    GpuTimingBreakdown run_fleet_fp32(
        const std::vector<DeviceComponentMeta>& meta,
        const std::vector<std::vector<double>>& all_observations,
        std::vector<DeviceComponentStats>& stats_out,
        uint64_t seed = 42
    ) {
        int num_comps = static_cast<int>(meta.size());
        stats_out.resize(num_comps);
        int total_Nx = 0;
        for (const auto& m : meta) total_Nx += m.Nx;

        std::vector<float> sx0(total_Nx), sx1(total_Nx), sw(total_Nx);
        std::vector<float> scr0(total_Nx), scr1(total_Nx);
        std::vector<double> p_j(total_Nx);

        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            for (int j = 0; j < m.Nx; ++j) {
                int g_idx = m.offset_Nx + j;
                DeviceRng rng;
                rng.init(seed, m.id, j, 0, 0);
                float z0, z1;
                rng.normal2_f(z0, z1);
                sx0[g_idx] = static_cast<float>(m.initial_state[0]) + z0 * static_cast<float>(m.process_noise_std[0]) * 3.0f;
                sx1[g_idx] = static_cast<float>(m.initial_state[1]) + z1 * static_cast<float>(m.process_noise_std[1]) * 3.0f;
                sw[g_idx] = 1.0f / static_cast<float>(m.Nx);
            }
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        long long filter_steps = 0;
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            const auto& obs_seq = all_observations[c];
            float pstd0 = static_cast<float>(m.process_noise_std[0]);
            float pstd1 = static_cast<float>(m.process_noise_std[1]);
            float sig = static_cast<float>(m.measurement_noise_std);
            float dt_f = static_cast<float>(m.dt);
            float inv_2s2 = 1.0f / (2.0f * sig * sig);
            float norm_f = 1.0f / (std::sqrt(2.0f * 3.14159265358979323846f) * sig);
            int off = m.offset_Nx;
            int Nx = m.Nx;

            for (size_t step = 0; step < obs_seq.size(); ++step) {
                float obs = static_cast<float>(obs_seq[step]);
                float sum_w = 0.0f;
                for (int j = 0; j < Nx; ++j) {
                    int g_idx = off + j;
                    DeviceRng rng;
                    rng.init(seed, m.id, g_idx, 0, static_cast<int>(step));
                    float z0, z1;
                    rng.normal2_f(z0, z1);
                    float noise[2] = { z0 * pstd0, z1 * pstd1 };
                    float in_s[2] = { sx0[g_idx], sx1[g_idx] };
                    float out_s[2];
                    step_model_device_t<float>(m.family_id, in_s, out_s, noise, dt_f);
                    sx0[g_idx] = out_s[0];
                    sx1[g_idx] = out_s[1];
                    float diff = obs - out_s[0];
                    float lik = norm_f * std::exp(-(diff * diff) * inv_2s2) + 1e-30f;
                    sw[g_idx] *= lik;
                    sum_w += sw[g_idx];
                }
                float inv_sw = 1.0f / (sum_w > 1e-30f ? sum_w : 1e-30f);
                float sum_sq = 0.0f;
                for (int j = 0; j < Nx; ++j) {
                    sw[off + j] *= inv_sw;
                    sum_sq += sw[off + j] * sw[off + j];
                }
                float ess = 1.0f / (sum_sq > 1e-30f ? sum_sq : 1e-30f);
                if (ess < Nx * 0.5f) {
                    DeviceRng rng;
                    rng.init(seed, m.id, 0, 0, static_cast<int>(step));
                    float u0 = static_cast<float>(rng.uniform()) / Nx;
                    float cumsum = sw[off];
                    int idx = 0;
                    for (int j = 0; j < Nx; ++j) {
                        float target = u0 + static_cast<float>(j) / Nx;
                        while (target > cumsum && idx < Nx - 1) {
                            idx++;
                            cumsum += sw[off + idx];
                        }
                        scr0[off + j] = sx0[off + idx];
                        scr1[off + j] = sx1[off + idx];
                    }
                    for (int j = 0; j < Nx; ++j) {
                        sx0[off + j] = scr0[off + j];
                        sx1[off + j] = scr1[off + j];
                        sw[off + j] = 1.0f / Nx;
                    }
                }
                filter_steps += Nx;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double filter_time = std::chrono::duration<double>(t1 - t0).count();

        long long predict_steps = 0;
        long long active_warp = 0, total_warp = 0;
        std::vector<int> all_ruls;
        size_t total_ruls = 0;
        for (const auto& m : meta) total_ruls += static_cast<size_t>(m.Nx) * m.Nu;
        all_ruls.resize(total_ruls);
        std::vector<size_t> comp_rul_off(num_comps, 0);
        for (int c = 1; c < num_comps; ++c) {
            comp_rul_off[c] = comp_rul_off[c - 1] + static_cast<size_t>(meta[c - 1].Nx) * meta[c - 1].Nu;
        }

        #pragma omp parallel for schedule(dynamic) reduction(+:predict_steps, active_warp, total_warp)
        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            float pstd0 = static_cast<float>(m.process_noise_std[0]);
            float pstd1 = static_cast<float>(m.process_noise_std[1]);
            float dt_f = static_cast<float>(m.dt);
            float thresh_f = static_cast<float>(m.threshold);
            int padded_Nu = ((m.Nu + 31) / 32) * 32;

            for (int j = 0; j < m.Nx; ++j) {
                int g_idx = m.offset_Nx + j;
                float s_init0 = sx0[g_idx], s_init1 = sx1[g_idx];
                int fails = 0;
                for (int k = 0; k < m.Nu; ++k) {
                    DeviceRng rng;
                    rng.init(seed, m.id, j, k, 0);
                    float s[2] = { s_init0, s_init1 };
                    int rul = config.max_horizon;
                    for (int h = 1; h <= config.max_horizon; ++h) {
                        float z0, z1;
                        rng.normal2_f(z0, z1);
                        float noise[2] = { z0 * pstd0, z1 * pstd1 };
                        float next_s[2];
                        step_model_device_t<float>(m.family_id, s, next_s, noise, dt_f);
                        s[0] = next_s[0];
                        s[1] = next_s[1];
                        if (is_failed_device_t<float>(m.family_id, s[0], thresh_f)) {
                            rul = h;
                            break;
                        }
                    }
                    all_ruls[comp_rul_off[c] + static_cast<size_t>(j) * m.Nu + k] = rul;
                    if (rul <= m.tau_i) fails++;
                    predict_steps += rul;
                }
                p_j[g_idx] = static_cast<double>(fails) / m.Nu;
                active_warp += m.Nu;
                total_warp += (config.mapping == MAP_M1) ? padded_Nu : m.Nu;
            }
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        double predict_time = std::chrono::duration<double>(t2 - t1).count();

        DevicePredictSoA p_soa;
        p_soa.p_j = p_j.data();
        p_soa.ruls = all_ruls.data();
        p_soa.stats = stats_out.data();

        for (int c = 0; c < num_comps; ++c) {
            const auto& m = meta[c];
            aggregate_component_stats(m.id, m.offset_Nx, m.Nx, m.Nu, m.p_star, p_soa, stats_out[c]);
        }

        auto t3 = std::chrono::high_resolution_clock::now();
        double agg_time = std::chrono::duration<double>(t3 - t2).count();
        double total_time = std::chrono::duration<double>(t3 - t0).count();

        GpuTimingBreakdown tb;
        tb.filter_time_sec = filter_time;
        tb.predict_time_sec = predict_time;
        tb.aggregate_time_sec = agg_time;
        tb.total_time_sec = total_time;
        tb.warp_execution_efficiency = (total_warp > 0) ? (static_cast<double>(active_warp) / total_warp) : 1.0;
        tb.total_particle_steps = filter_steps + predict_steps;
        return tb;
    }

    // Round-based decision-focused sampler (C1 + C2) on REAL particle filter + MC predictions
    struct RoundSamplerResult {
        std::string policy;
        long long total_predict_steps;
        long long total_filter_steps;
        double filter_time_sec;
        double predict_time_sec;
        double total_time_sec;
        double mean_nu;
        double undecided_rate;
        int state_limited_count;
        int rounds_executed;
        std::vector<int> allocated_nu;
        std::vector<DeviceComponentStats> stats;
    };

    RoundSamplerResult run_rounds(
        const std::vector<DeviceComponentMeta>& meta,
        const std::vector<std::vector<double>>& all_observations,
        const std::string& policy = "P5",
        long long total_step_budget = 60000000LL,
        int Nu0 = 4,
        int R_max = 6,
        double z_r = 2.63826, // Bonferroni Phi^-1(1 - 0.05/(2*6))
        int Nu_max_round = 64,
        int Nu_max_total = 128,
        int est_horizon = 45,
        uint64_t seed = 42
    ) {
        int M = static_cast<int>(meta.size());
        std::vector<DeviceComponentMeta> work_meta = meta;
        // Policy-specific Nx sizing
        int curr_off = 0;
        for (int c = 0; c < M; ++c) {
            if (policy == "P3") {
                work_meta[c].Nx = std::min(1000, std::max(100, static_cast<int>(meta[c].Nx * 1.5)));
            }
            work_meta[c].offset_Nx = curr_off;
            curr_off += work_meta[c].Nx;
        }
        int total_Nx = curr_off;

        std::vector<double> sx0(total_Nx), sx1(total_Nx), sw(total_Nx), scr0(total_Nx), scr1(total_Nx);
        std::vector<double> ess_out(M), sum_w_out(M), p_j(total_Nx, 0.0);
        std::vector<int> fail_counts(total_Nx, 0);
        std::vector<int> total_Nu(M, 0);
        std::vector<int> is_decided(M, 0);
        std::vector<int> is_state_lim(M, 0);

        DeviceFilterSoA f_soa{sx0.data(), sx1.data(), sw.data(), scr0.data(), scr1.data(), ess_out.data(), sum_w_out.data()};

        for (int c = 0; c < M; ++c) {
            const auto& m = work_meta[c];
            for (int j = 0; j < m.Nx; ++j) {
                int g_idx = m.offset_Nx + j;
                DeviceRng rng;
                rng.init(seed, m.id, j, 0, 0);
                double z0, z1;
                rng.normal2(z0, z1);
                sx0[g_idx] = m.initial_state[0] + z0 * m.process_noise_std[0] * 3.0;
                sx1[g_idx] = m.initial_state[1] + z1 * m.process_noise_std[1] * 3.0;
                sw[g_idx] = 1.0 / m.Nx;
            }
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        long long filter_steps = 0;

        #pragma omp parallel for schedule(dynamic) reduction(+:filter_steps)
        for (int c = 0; c < M; ++c) {
            const auto& m = work_meta[c];
            const auto& obs_seq = all_observations[c];
            DeviceModelParams comp_mod = models[m.family_id];
            comp_mod.threshold = m.threshold;
            comp_mod.is_lower_threshold = m.is_lower_threshold;
            comp_mod.dt = m.dt;
            comp_mod.measurement_noise_std = m.measurement_noise_std;
            comp_mod.process_noise_std[0] = m.process_noise_std[0];
            comp_mod.process_noise_std[1] = m.process_noise_std[1];

            for (size_t step = 0; step < obs_seq.size(); ++step) {
                double obs = obs_seq[step];
                for (int j = 0; j < m.Nx; ++j) {
                    filter_step_particle(m.offset_Nx + j, m.id, comp_mod, obs, f_soa, seed, static_cast<int>(step));
                }
                resample_component(m.id, m.offset_Nx, m.Nx, f_soa, seed, static_cast<int>(step));
                filter_steps += m.Nx;
            }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double filter_time = std::chrono::duration<double>(t1 - t0).count();

        std::vector<DeviceComponentStats> stats_out(M);
        long long predict_steps = 0;
        long long budget_rem = total_step_budget;

        auto run_predict_batch = [&](const std::vector<int>& comp_ids, const std::vector<int>& nu_add) {
            long long batch_steps = 0;
            #pragma omp parallel for schedule(dynamic) reduction(+:batch_steps)
            for (size_t idx = 0; idx < comp_ids.size(); ++idx) {
                int c = comp_ids[idx];
                int add_nu = nu_add[idx];
                int start_k = total_Nu[c];
                const auto& m = work_meta[c];
                DeviceModelParams comp_mod = models[m.family_id];
                comp_mod.threshold = m.threshold;
                comp_mod.is_lower_threshold = m.is_lower_threshold;
                comp_mod.dt = m.dt;
                comp_mod.measurement_noise_std = m.measurement_noise_std;
                comp_mod.process_noise_std[0] = m.process_noise_std[0];
                comp_mod.process_noise_std[1] = m.process_noise_std[1];

                for (int j = 0; j < m.Nx; ++j) {
                    int g_idx = m.offset_Nx + j;
                    double s0 = sx0[g_idx], s1 = sx1[g_idx];
                    int new_fails = 0;
                    for (int dk = 0; dk < add_nu; ++dk) {
                        int k = start_k + dk;
                        DeviceRng rng;
                        rng.init(seed, m.id, j, k, 0);
                        double s[2] = { s0, s1 };
                        int rul = config.max_horizon;
                        for (int h = 1; h <= config.max_horizon; ++h) {
                            double z0, z1;
                            rng.normal2(z0, z1);
                            double noise[2] = { z0 * comp_mod.process_noise_std[0], z1 * comp_mod.process_noise_std[1] };
                            double next_s[2];
                            step_model_device(comp_mod.family_id, s, next_s, noise, comp_mod.dt);
                            s[0] = next_s[0];
                            s[1] = next_s[1];
                            if (is_failed_device(comp_mod.family_id, s[0], comp_mod.threshold)) {
                                rul = h;
                                break;
                            }
                        }
                        if (rul <= m.tau_i) new_fails++;
                        batch_steps += rul;
                    }
                    fail_counts[g_idx] += new_fails;
                    p_j[g_idx] = static_cast<double>(fail_counts[g_idx]) / (start_k + add_nu);
                }
            }
            for (size_t idx = 0; idx < comp_ids.size(); ++idx) {
                int c = comp_ids[idx];
                total_Nu[c] += nu_add[idx];
            }
            return batch_steps;
        };

        auto update_anova_and_decide = [&](const std::vector<int>& comp_ids) {
            for (int c : comp_ids) {
                const auto& m = work_meta[c];
                int off = m.offset_Nx;
                int Nx = m.Nx;
                int Nu = total_Nu[c];
                double sum_p = 0.0;
                for (int j = 0; j < Nx; ++j) sum_p += p_j[off + j];
                double P_hat = sum_p / Nx;
                double sq_diff = 0.0;
                for (int j = 0; j < Nx; ++j) {
                    double d = p_j[off + j] - P_hat;
                    sq_diff += d * d;
                }
                double var_pj = (Nx > 1) ? (sq_diff / (Nx - 1)) : 0.0;
                double MS_between = Nu * var_pj;
                double MS_within = 0.0;
                if (Nu > 1) {
                    double sw_sum = 0.0;
                    for (int j = 0; j < Nx; ++j) {
                        double p = p_j[off + j];
                        sw_sum += (p * (1.0 - p) * Nu) / (Nu - 1);
                    }
                    MS_within = sw_sum / Nx;
                }
                double sigma_w2 = MS_within;
                double diff = (MS_between - MS_within) / (Nu > 1 ? Nu : 1);
                double sigma_b2 = (diff > 1e-12) ? diff : 1e-12;
                double SE_cluster = std::sqrt(var_pj / Nx > 0.0 ? var_pj / Nx : 0.0);
                if (SE_cluster < 1e-7) {
                    double p_adj = (sum_p + 0.5) / (Nx + 1.0);
                    SE_cluster = std::sqrt(p_adj * (1.0 - p_adj) / Nx);
                }
                double SE_naive = std::sqrt((P_hat * (1.0 - P_hat)) / (Nx * Nu) > 0.0 ? (P_hat * (1.0 - P_hat)) / (Nx * Nu) : 0.0);

                stats_out[c].id = m.id;
                stats_out[c].P_hat = P_hat;
                stats_out[c].sigma_b2 = sigma_b2;
                stats_out[c].sigma_w2 = sigma_w2;
                stats_out[c].SE_cluster = SE_cluster;
                stats_out[c].SE_naive = SE_naive;
                stats_out[c].is_state_limited = is_state_lim[c];
                stats_out[c].decision = (P_hat > m.p_star) ? 1 : 0;

                if (std::abs(P_hat - m.p_star) > z_r * SE_cluster) {
                    is_decided[c] = 1;
                    stats_out[c].is_decided = 1;
                } else {
                    stats_out[c].is_decided = 0;
                }
            }
        };

        // Pilot Round
        int nu_pilot = (policy == "P4" || policy == "P5") ? Nu0 : (policy == "P1" ? 50 : 20);
        std::vector<int> all_ids(M), pilot_nu(M, nu_pilot);
        for (int c = 0; c < M; ++c) all_ids[c] = c;
        long long pilot_steps = run_predict_batch(all_ids, pilot_nu);
        predict_steps += pilot_steps;
        budget_rem -= pilot_steps;
        update_anova_and_decide(all_ids);

        int rounds_done = 1;
        if (policy == "P4" || policy == "P5") {
            for (int r = 1; r < R_max; ++r) {
                if (budget_rem <= 0) break;
                struct Cand { long long cost; int c; int extra_nu; int state_lim; };
                std::vector<Cand> cands;
                for (int c = 0; c < M; ++c) {
                    if (is_decided[c]) continue;
                    int cur_nu = total_Nu[c];
                    if (cur_nu >= Nu_max_total) continue;
                    int Nx = work_meta[c].Nx;
                    int extra_nu = 16;
                    int slim = 0;
                    if (policy == "P5") {
                        double delta = std::abs(stats_out[c].P_hat - work_meta[c].p_star);
                        if (delta < 1e-4) delta = 1e-4;
                        double V_target = (delta / z_r) * (delta / z_r);
                        double vb = stats_out[c].sigma_b2 / Nx;
                        if (vb >= V_target) {
                            extra_nu = Nu_max_round;
                            slim = 1;
                        } else {
                            double denom = Nx * (V_target - vb);
                            if (denom <= 1e-12) {
                                extra_nu = Nu_max_round;
                                slim = 1;
                            } else {
                                extra_nu = static_cast<int>(std::ceil(stats_out[c].sigma_w2 / denom));
                                if (extra_nu < 1) extra_nu = 1;
                                if (extra_nu > Nu_max_round) extra_nu = Nu_max_round;
                            }
                        }
                    }
                    if (cur_nu + extra_nu > Nu_max_total) extra_nu = Nu_max_total - cur_nu;
                    if (extra_nu <= 0) continue;
                    long long cost = static_cast<long long>(Nx) * extra_nu * est_horizon;
                    cands.push_back({cost, c, extra_nu, slim});
                }
                if (cands.empty()) break;
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.cost < b.cost; });

                std::vector<int> round_ids, round_nu;
                for (const auto& cd : cands) {
                    if (budget_rem >= cd.cost) {
                        budget_rem -= cd.cost;
                        is_state_lim[cd.c] = cd.state_lim;
                        round_ids.push_back(cd.c);
                        round_nu.push_back(cd.extra_nu);
                    }
                }
                if (round_ids.empty()) break;
                long long r_steps = run_predict_batch(round_ids, round_nu);
                predict_steps += r_steps;
                update_anova_and_decide(round_ids);
                rounds_done++;
            }
        }

        auto t2 = std::chrono::high_resolution_clock::now();
        double predict_time = std::chrono::duration<double>(t2 - t1).count();
        double total_time = std::chrono::duration<double>(t2 - t0).count();

        double sum_nu = 0.0;
        int undec = 0, slim_cnt = 0;
        for (int c = 0; c < M; ++c) {
            sum_nu += total_Nu[c];
            if (!is_decided[c]) undec++;
            if (is_state_lim[c]) slim_cnt++;
        }

        RoundSamplerResult res;
        res.policy = policy;
        res.total_predict_steps = predict_steps;
        res.total_filter_steps = filter_steps;
        res.filter_time_sec = filter_time;
        res.predict_time_sec = predict_time;
        res.total_time_sec = total_time;
        res.mean_nu = sum_nu / M;
        res.undecided_rate = static_cast<double>(undec) / M;
        res.state_limited_count = slim_cnt;
        res.rounds_executed = rounds_done;
        res.allocated_nu = total_Nu;
        res.stats = std::move(stats_out);
        return res;
    }
};

} // namespace pf_gpu

#endif // PF_FLEET_GPU_SIM_HPP
