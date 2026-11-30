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
};

} // namespace pf_gpu

#endif // PF_FLEET_GPU_SIM_HPP
