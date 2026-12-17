#include "gpu_sim.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

// Parse fleet JSON into DeviceComponentMeta and observation sequences
bool load_fleet(const std::string& path, 
                std::vector<pf_gpu::DeviceComponentMeta>& meta,
                std::vector<std::vector<double>>& observations,
                int override_Nx, int override_Nu) {
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Failed to open fleet file: " << path << std::endl;
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    size_t comp_pos = content.find("\"components\":");
    if (comp_pos == std::string::npos) return false;

    size_t cur = comp_pos;
    int curr_offset = 0;

    while (true) {
        size_t id_p = content.find("\"id\":", cur);
        if (id_p == std::string::npos) break;

        pf_gpu::DeviceComponentMeta m;
        size_t id_val_start = id_p + 5;
        while (content[id_val_start] == ' ' || content[id_val_start] == '\t') id_val_start++;
        m.id = std::stoi(content.substr(id_val_start, content.find(",", id_val_start) - id_val_start));

        size_t fam_p = content.find("\"family_id\":", cur);
        m.family_id = std::stoi(content.substr(fam_p + 12, content.find(",", fam_p) - (fam_p + 12)));

        size_t eval_p = content.find("\"eval_time\":", cur);
        m.eval_time = std::stoi(content.substr(eval_p + 12, content.find(",", eval_p) - (eval_p + 12)));

        size_t rul_p = content.find("\"true_rul\":", cur);
        m.true_rul = std::stoi(content.substr(rul_p + 11, content.find(",", rul_p) - (rul_p + 11)));

        size_t tau_p = content.find("\"tau_i\":", cur);
        m.tau_i = std::stoi(content.substr(tau_p + 8, content.find(",", tau_p) - (tau_p + 8)));

        size_t ps_p = content.find("\"p_star\":", cur);
        m.p_star = std::stod(content.substr(ps_p + 9, content.find(",", ps_p) - (ps_p + 9)));

        // threshold
        size_t th_p = content.find("\"threshold\":", cur);
        m.threshold = std::stod(content.substr(th_p + 12, content.find(",", th_p) - (th_p + 12)));

        // is_lower_threshold
        size_t lt_p = content.find("\"is_lower_threshold\":", cur);
        m.is_lower_threshold = (content.find("true", lt_p) < content.find(",", lt_p)) ? 1 : 0;

        // dt
        size_t dt_p = content.find("\"dt\":", cur);
        m.dt = std::stod(content.substr(dt_p + 5, content.find(",", dt_p) - (dt_p + 5)));

        // measurement_noise_std
        size_t mn_p = content.find("\"measurement_noise_std\":", cur);
        m.measurement_noise_std = std::stod(content.substr(mn_p + 24, content.find(",", mn_p) - (mn_p + 24)));

        // process_noise_std: [v0, v1]
        size_t pn_key = content.find("\"process_noise_std\":", cur);
        size_t pn_bracket = content.find("[", pn_key);
        size_t pn_end = content.find("]", pn_bracket);
        std::string pn_str = content.substr(pn_bracket + 1, pn_end - (pn_bracket + 1));
        size_t c_pos = pn_str.find(",");
        m.process_noise_std[0] = std::stod(pn_str.substr(0, c_pos));
        m.process_noise_std[1] = std::stod(pn_str.substr(c_pos + 1));

        // initial_state: [s0, s1]
        size_t is_key = content.find("\"initial_state\":", cur);
        size_t is_bracket = content.find("[", is_key);
        size_t is_end = content.find("]", is_bracket);
        std::string is_str = content.substr(is_bracket + 1, is_end - (is_bracket + 1));
        size_t ic_pos = is_str.find(",");
        m.initial_state[0] = std::stod(is_str.substr(0, ic_pos));
        m.initial_state[1] = std::stod(is_str.substr(ic_pos + 1));

        m.Nx = (override_Nx > 0) ? override_Nx : 300;
        m.Nu = (override_Nu > 0) ? override_Nu : 20;
        m.offset_Nx = curr_offset;
        curr_offset += m.Nx;
        m.mission_id = m.id % 10;

        // Observations
        size_t obs_key = content.find("\"observations\":", cur);
        size_t obs_bracket = content.find("[", obs_key);
        size_t obs_end = content.find("]", obs_bracket);
        std::string obs_str = content.substr(obs_bracket + 1, obs_end - (obs_bracket + 1));
        std::vector<double> obs_vec;
        size_t o_start = 0;
        while (o_start < obs_str.size()) {
            size_t next_comma = obs_str.find(",", o_start);
            if (next_comma == std::string::npos) next_comma = obs_str.size();
            std::string token = obs_str.substr(o_start, next_comma - o_start);
            token.erase(0, token.find_first_not_of(" \t\n\r"));
            token.erase(token.find_last_not_of(" \t\n\r") + 1);
            if (!token.empty()) obs_vec.push_back(std::stod(token));
            o_start = next_comma + 1;
        }

        meta.push_back(m);
        observations.push_back(obs_vec);
        cur = obs_end + 1;
    }

    return !meta.empty();
}

int main(int argc, char* argv[]) {
    std::string fleet_path = "pf-fleet/fleet/fleet_100.json";
    int Nx = 300;
    int Nu = 20;
    int threads = 8;
    bool fp32 = false;
    pf_gpu::MappingVariant mapping = pf_gpu::MAP_M1;
    pf_gpu::BatchVariant batching = pf_gpu::BATCH_G1;
    std::string out_path = "pf-fleet/gpu/results_gpu.json";
    std::string csv_path = "pf-fleet/bench/gpu_benchmarks.csv";
    std::string mode = "fixed";
    std::string policy = "P5";
    long long budget = 60000000LL;
    int Nu0 = 4;
    int Rmax = 6;
    uint64_t base_seed = 42ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fleet" && i + 1 < argc) fleet_path = argv[++i];
        else if (arg == "--Nx" && i + 1 < argc) Nx = std::stoi(argv[++i]);
        else if (arg == "--Nu" && i + 1 < argc) Nu = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (arg == "--mapping" && i + 1 < argc) {
            std::string m = argv[++i];
            mapping = (m == "M2") ? pf_gpu::MAP_M2 : pf_gpu::MAP_M1;
        }
        else if (arg == "--batch" && i + 1 < argc) {
            std::string b = argv[++i];
            batching = (b == "G0") ? pf_gpu::BATCH_G0 : pf_gpu::BATCH_G1;
        }
        else if (arg == "--fp32") fp32 = true;
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--policy" && i + 1 < argc) policy = argv[++i];
        else if (arg == "--budget" && i + 1 < argc) budget = std::stoll(argv[++i]);
        else if (arg == "--Nu0" && i + 1 < argc) Nu0 = std::stoi(argv[++i]);
        else if (arg == "--Rmax" && i + 1 < argc) Rmax = std::stoi(argv[++i]);
        else if (arg == "--output" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
    }

    std::cout << "========================================================\n";
    std::cout << "Batched GPU Prognostics Engine (M1/M2, G0/G1)\n";
    std::cout << "Fleet file : " << fleet_path << "\n";
    std::cout << "Config     : Mode=" << mode << ", Nx=" << Nx << ", Nu=" << Nu 
              << ", Precision=" << (fp32 ? "FP32" : "FP64")
              << ", Mapping=" << (mapping == pf_gpu::MAP_M1 ? "M1" : "M2")
              << ", Batch=" << (batching == pf_gpu::BATCH_G1 ? "G1_Batched" : "G0_PerComp") << "\n";
    std::cout << "========================================================\n";

    std::vector<pf_gpu::DeviceComponentMeta> meta;
    std::vector<std::vector<double>> observations;
    if (!load_fleet(fleet_path, meta, observations, Nx, Nu)) {
        std::cerr << "Failed to load components from " << fleet_path << "\n";
        return 1;
    }
    std::cout << "Loaded " << meta.size() << " components successfully.\n";

    omp_set_num_threads(threads);

    pf_gpu::GpuSimConfig cfg;
    cfg.mapping = mapping;
    cfg.batching = batching;
    cfg.use_fp32 = fp32;

    pf_gpu::GpuEngineSimulator sim(cfg);

    if (mode == "rounds") {
        auto rres = sim.run_rounds(meta, observations, policy, budget, Nu0, Rmax, 2.63826, 64, 128, 45, base_seed);
        int dec_err = 0;
        for (size_t i = 0; i < meta.size(); ++i) {
            int d_true = (meta[i].true_rul <= meta[i].tau_i) ? 1 : 0;
            if (rres.stats[i].decision != d_true) dec_err++;
        }
        double err_rate = static_cast<double>(dec_err) / meta.size();
        std::cout << "Rounds Policy " << policy
                  << " | PredictSteps=" << rres.total_predict_steps
                  << " | MeanNu=" << rres.mean_nu
                  << " | DecErr=" << err_rate * 100.0 << "%"
                  << " | Undec=" << rres.undecided_rate * 100.0 << "%"
                  << " | WallTime=" << rres.total_time_sec << "s\n";

        std::ofstream out(out_path);
        out << "{\n  \"mode\": \"rounds\",\n  \"policy\": \"" << policy << "\",\n"
            << "  \"fleet_size\": " << meta.size() << ",\n"
            << "  \"total_filter_steps\": " << rres.total_filter_steps << ",\n"
            << "  \"total_predict_steps\": " << rres.total_predict_steps << ",\n"
            << "  \"filter_time_sec\": " << rres.filter_time_sec << ",\n"
            << "  \"predict_time_sec\": " << rres.predict_time_sec << ",\n"
            << "  \"wall_time_sec\": " << rres.total_time_sec << ",\n"
            << "  \"mean_nu\": " << rres.mean_nu << ",\n"
            << "  \"undecided_rate\": " << rres.undecided_rate << ",\n"
            << "  \"decision_error_rate\": " << err_rate << ",\n"
            << "  \"rounds_executed\": " << rres.rounds_executed << ",\n"
            << "  \"results\": [\n";
        for (size_t i = 0; i < rres.stats.size(); ++i) {
            const auto& s = rres.stats[i];
            out << "    {\"id\": " << s.id
                << ", \"P_hat\": " << s.P_hat
                << ", \"SE_cluster\": " << s.SE_cluster
                << ", \"sigma_b2\": " << s.sigma_b2
                << ", \"sigma_w2\": " << s.sigma_w2
                << ", \"allocated_nu\": " << rres.allocated_nu[i]
                << ", \"is_decided\": " << s.is_decided
                << ", \"decision\": " << s.decision
                << "}" << (i + 1 < rres.stats.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();
        return 0;
    }

    std::vector<pf_gpu::DeviceComponentStats> stats;
    auto timing = fp32 ? sim.run_fleet_fp32(meta, observations, stats, base_seed)
                       : sim.run_fleet(meta, observations, stats, base_seed);

    double throughput = timing.total_particle_steps / (timing.total_time_sec > 1e-9 ? timing.total_time_sec : 1e-9);

    std::cout << "\nExecution Summary:\n";
    std::cout << "  Total Wall Time        : " << timing.total_time_sec << " s\n";
    std::cout << "    - Filter Time        : " << timing.filter_time_sec << " s\n";
    std::cout << "    - Predict Time       : " << timing.predict_time_sec << " s\n";
    std::cout << "    - Aggregate Time     : " << timing.aggregate_time_sec << " s\n";
    std::cout << "  Warp Execution Effic.  : " << timing.warp_execution_efficiency * 100.0 << " %\n";
    std::cout << "  Throughput             : " << throughput << " particle-steps/sec\n";

    // Write JSON results
    std::ofstream out(out_path);
    out << "{\n  \"fleet_size\": " << meta.size() << ",\n";
    out << "  \"Nx\": " << Nx << ",\n";
    out << "  \"Nu\": " << Nu << ",\n";
    out << "  \"mapping\": \"" << (mapping == pf_gpu::MAP_M1 ? "M1" : "M2") << "\",\n";
    out << "  \"batching\": \"" << (batching == pf_gpu::BATCH_G1 ? "G1" : "G0") << "\",\n";
    out << "  \"precision\": \"" << (fp32 ? "FP32" : "FP64") << "\",\n";
    out << "  \"wall_time_sec\": " << timing.total_time_sec << ",\n";
    out << "  \"filter_time_sec\": " << timing.filter_time_sec << ",\n";
    out << "  \"predict_time_sec\": " << timing.predict_time_sec << ",\n";
    out << "  \"aggregate_time_sec\": " << timing.aggregate_time_sec << ",\n";
    out << "  \"warp_efficiency\": " << timing.warp_execution_efficiency << ",\n";
    out << "  \"results\": [\n";
    for (size_t i = 0; i < stats.size(); ++i) {
        const auto& s = stats[i];
        out << "    {\"id\": " << s.id
            << ", \"P_hat\": " << s.P_hat
            << ", \"SE_cluster\": " << s.SE_cluster
            << ", \"SE_naive\": " << s.SE_naive
            << ", \"sigma_b2\": " << s.sigma_b2
            << ", \"sigma_w2\": " << s.sigma_w2
            << ", \"median_rul\": " << s.median_rul
            << ", \"rul_p05\": " << s.rul_p05
            << ", \"rul_p95\": " << s.rul_p95
            << ", \"decision\": " << s.decision
            << "}" << (i + 1 < stats.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();

    // Check if csv exists
    bool write_header = false;
    {
        std::ifstream fchk(csv_path);
        if (!fchk.good()) write_header = true;
    }
    std::ofstream csv(csv_path, std::ios::app);
    if (write_header) {
        csv << "fleet_size,Nx,Nu,mapping,batching,precision,filter_sec,predict_sec,aggregate_sec,total_sec,warp_efficiency,throughput\n";
    }
    csv << meta.size() << "," << Nx << "," << Nu << ","
        << (mapping == pf_gpu::MAP_M1 ? "M1" : "M2") << ","
        << (batching == pf_gpu::BATCH_G1 ? "G1" : "G0") << ","
        << (fp32 ? "FP32" : "FP64") << ","
        << timing.filter_time_sec << ","
        << timing.predict_time_sec << ","
        << timing.aggregate_time_sec << ","
        << timing.total_time_sec << ","
        << timing.warp_execution_efficiency << ","
        << throughput << "\n";
    csv.close();

    std::cout << "Saved results to " << out_path << "\n";
    std::cout << "Appended benchmark log to " << csv_path << "\n";

    return 0;
}
