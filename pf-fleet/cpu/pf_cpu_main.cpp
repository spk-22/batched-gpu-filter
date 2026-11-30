#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <omp.h>
#include "particle_filter.hpp"

// Simple JSON parser for fleet format
struct ComponentInput {
    int id;
    int family_id;
    int eval_time;
    int eol_true;
    int true_rul;
    int tau_i;
    double p_star;
    double threshold;
    bool is_lower_threshold;
    double dt;
    double process_noise_std[2];
    double measurement_noise_std;
    double initial_state[2];
    std::vector<double> observations;
};

std::vector<ComponentInput> load_fleet_json(const std::string& path) {
    std::vector<ComponentInput> fleet;
    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Error opening file: " << path << std::endl;
        return fleet;
    }

    std::string line;
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    // Find components array
    size_t comp_pos = content.find("\"components\":");
    if (comp_pos == std::string::npos) return fleet;

    size_t cur = comp_pos;
    while (true) {
        size_t id_p = content.find("\"id\":", cur);
        if (id_p == std::string::npos) break;

        ComponentInput c;
        // Parse id
        size_t id_val_start = id_p + 5;
        while (content[id_val_start] == ' ' || content[id_val_start] == '\t') id_val_start++;
        c.id = std::stoi(content.substr(id_val_start, content.find(",", id_val_start) - id_val_start));

        // family_id
        size_t fam_p = content.find("\"family_id\":", cur);
        c.family_id = std::stoi(content.substr(fam_p + 12, content.find(",", fam_p) - (fam_p + 12)));

        // eval_time
        size_t eval_p = content.find("\"eval_time\":", cur);
        c.eval_time = std::stoi(content.substr(eval_p + 12, content.find(",", eval_p) - (eval_p + 12)));

        // true_rul
        size_t rul_p = content.find("\"true_rul\":", cur);
        c.true_rul = std::stoi(content.substr(rul_p + 11, content.find(",", rul_p) - (rul_p + 11)));

        // tau_i
        size_t tau_p = content.find("\"tau_i\":", cur);
        c.tau_i = std::stoi(content.substr(tau_p + 8, content.find(",", tau_p) - (tau_p + 8)));

        // p_star
        size_t ps_p = content.find("\"p_star\":", cur);
        c.p_star = std::stod(content.substr(ps_p + 9, content.find(",", ps_p) - (ps_p + 9)));

        // threshold
        size_t th_p = content.find("\"threshold\":", cur);
        c.threshold = std::stod(content.substr(th_p + 12, content.find(",", th_p) - (th_p + 12)));

        // is_lower_threshold
        size_t lt_p = content.find("\"is_lower_threshold\":", cur);
        c.is_lower_threshold = (content.find("true", lt_p) < content.find(",", lt_p));

        // dt
        size_t dt_p = content.find("\"dt\":", cur);
        c.dt = std::stod(content.substr(dt_p + 5, content.find(",", dt_p) - (dt_p + 5)));

        // measurement_noise_std
        size_t mn_p = content.find("\"measurement_noise_std\":", cur);
        c.measurement_noise_std = std::stod(content.substr(mn_p + 24, content.find(",", mn_p) - (mn_p + 24)));

        // process_noise_std: [v0, v1]
        size_t pn_key = content.find("\"process_noise_std\":", cur);
        size_t pn_bracket = content.find("[", pn_key);
        size_t pn_end = content.find("]", pn_bracket);
        std::string pn_str = content.substr(pn_bracket + 1, pn_end - (pn_bracket + 1));
        size_t c_pos = pn_str.find(",");
        c.process_noise_std[0] = std::stod(pn_str.substr(0, c_pos));
        c.process_noise_std[1] = std::stod(pn_str.substr(c_pos + 1));

        // initial_state: [s0, s1]
        size_t is_key = content.find("\"initial_state\":", cur);
        size_t is_bracket = content.find("[", is_key);
        size_t is_end = content.find("]", is_bracket);
        std::string is_str = content.substr(is_bracket + 1, is_end - (is_bracket + 1));
        size_t ic_pos = is_str.find(",");
        c.initial_state[0] = std::stod(is_str.substr(0, ic_pos));
        c.initial_state[1] = std::stod(is_str.substr(ic_pos + 1));

        // observations: [ ... ]
        size_t obs_key = content.find("\"observations\":", cur);
        size_t obs_bracket = content.find("[", obs_key);
        size_t obs_end = content.find("]", obs_bracket);
        std::string obs_str = content.substr(obs_bracket + 1, obs_end - (obs_bracket + 1));
        size_t o_start = 0;
        while (o_start < obs_str.size()) {
            size_t next_comma = obs_str.find(",", o_start);
            if (next_comma == std::string::npos) next_comma = obs_str.size();
            std::string token = obs_str.substr(o_start, next_comma - o_start);
            // trim whitespace
            token.erase(0, token.find_first_not_of(" \t\n\r"));
            token.erase(token.find_last_not_of(" \t\n\r") + 1);
            if (!token.empty()) {
                c.observations.push_back(std::stod(token));
            }
            o_start = next_comma + 1;
        }

        fleet.push_back(c);
        cur = obs_end + 1;
    }

    return fleet;
}

int main(int argc, char* argv[]) {
    std::string fleet_path = "pf-fleet/fleet/fleet_100.json";
    int Nx = 1000;
    int Nu = 50;
    int num_threads = 1;
    std::string output_path = "pf-fleet/cpu/results_cpu.json";
    std::string pilot_csv = "pf-fleet/bench/pilot_cpu.csv";
    int max_horizon = 200;
    uint64_t base_seed = 1337ULL;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fleet" && i + 1 < argc) fleet_path = argv[++i];
        else if (arg == "--Nx" && i + 1 < argc) Nx = std::stoi(argv[++i]);
        else if (arg == "--Nu" && i + 1 < argc) Nu = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
        else if (arg == "--pilot_csv" && i + 1 < argc) pilot_csv = argv[++i];
        else if (arg == "--horizon" && i + 1 < argc) max_horizon = std::stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
    }

    std::cout << "========================================================\n";
    std::cout << "Batched Fleet Prognostics CPU Baseline (B0/B1)\n";
    std::cout << "Fleet file : " << fleet_path << "\n";
    std::cout << "Particles  : Nx = " << Nx << ", Nu = " << Nu << "\n";
    std::cout << "Threads    : " << num_threads << " (" << (num_threads == 1 ? "B0 Sequential" : "B1 OpenMP") << ")\n";
    std::cout << "========================================================\n";

    std::vector<ComponentInput> fleet = load_fleet_json(fleet_path);
    if (fleet.empty()) {
        std::cerr << "Loaded 0 components! Please check input file.\n";
        return 1;
    }
    std::cout << "Loaded " << fleet.size() << " components successfully.\n";

    std::vector<pf_fleet::ComponentPrognosticsResult> results(fleet.size());

    omp_set_num_threads(num_threads);

    auto t_start = std::chrono::high_resolution_clock::now();

    double total_filter_time = 0.0;
    double total_predict_time = 0.0;
    long long total_filter_steps = 0;
    long long total_predict_traj_steps = 0;

    #pragma omp parallel reduction(+:total_filter_time, total_predict_time, total_filter_steps, total_predict_traj_steps)
    {
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(fleet.size()); ++i) {
            const auto& comp = fleet[i];
            std::mt19937_64 rng(base_seed + static_cast<uint64_t>(comp.id) * 10007ULL);
            pf_fleet::ModelConfig mcfg = pf_fleet::get_default_model_config(comp.family_id);
            mcfg.threshold = comp.threshold;
            mcfg.is_lower_threshold = comp.is_lower_threshold;
            mcfg.dt = comp.dt;
            mcfg.process_noise_std[0] = comp.process_noise_std[0];
            mcfg.process_noise_std[1] = comp.process_noise_std[1];
            mcfg.measurement_noise_std = comp.measurement_noise_std;

            pf_fleet::ParticleFilter pf(Nx, Nu, mcfg);
            pf.init(comp.initial_state, rng);

            // 1. Filtering phase
            auto tf0 = std::chrono::high_resolution_clock::now();
            for (double y : comp.observations) {
                pf.filter_step(y, rng);
            }
            auto tf1 = std::chrono::high_resolution_clock::now();
            double f_sec = std::chrono::duration<double>(tf1 - tf0).count();

            // 2. Prediction phase
            auto tp0 = std::chrono::high_resolution_clock::now();
            auto res = pf.predict(comp.id, comp.eval_time, comp.true_rul, comp.tau_i, 
                                  comp.p_star, max_horizon, rng);
            auto tp1 = std::chrono::high_resolution_clock::now();
            double p_sec = std::chrono::duration<double>(tp1 - tp0).count();

            res.filter_time_sec = f_sec;
            res.predict_time_sec = p_sec;
            res.filter_particle_steps = static_cast<long long>(comp.observations.size()) * Nx;

            results[i] = res;

            total_filter_time += f_sec;
            total_predict_time += p_sec;
            total_filter_steps += res.filter_particle_steps;
            total_predict_traj_steps += res.predict_trajectory_steps;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_elapsed_wall = std::chrono::duration<double>(t_end - t_start).count();

    long long total_steps = total_filter_steps + total_predict_traj_steps;
    double steps_per_sec = total_steps / total_elapsed_wall;
    double c_x = (total_filter_steps > 0) ? (total_filter_time / total_filter_steps) : 0.0;
    double c_u = (total_predict_traj_steps > 0) ? (total_predict_time / total_predict_traj_steps) : 0.0;

    std::cout << "\nExecution Summary:\n";
    std::cout << "  Wall Clock Time        : " << total_elapsed_wall << " s\n";
    std::cout << "  Filter Particle-Steps  : " << total_filter_steps << " steps\n";
    std::cout << "  Predict Traj-Steps     : " << total_predict_traj_steps << " steps\n";
    std::cout << "  Total Particle-Steps   : " << total_steps << "\n";
    std::cout << "  Throughput             : " << steps_per_sec << " particle-steps/sec\n";
    std::cout << "  c_x (Filter cost/p/step): " << c_x * 1e6 << " microseconds\n";
    std::cout << "  c_u (Traj cost/p/step) : " << c_u * 1e6 << " microseconds\n";

    // Write results JSON
    std::ofstream out(output_path);
    out << "{\n  \"fleet_size\": " << fleet.size() << ",\n";
    out << "  \"Nx\": " << Nx << ",\n";
    out << "  \"Nu\": " << Nu << ",\n";
    out << "  \"threads\": " << num_threads << ",\n";
    out << "  \"wall_time_sec\": " << total_elapsed_wall << ",\n";
    out << "  \"particle_steps_per_sec\": " << steps_per_sec << ",\n";
    out << "  \"c_x_sec\": " << c_x << ",\n";
    out << "  \"c_u_sec\": " << c_u << ",\n";
    out << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\"id\": " << r.id 
            << ", \"family_id\": " << r.family_id
            << ", \"true_rul\": " << r.true_rul
            << ", \"tau_i\": " << r.tau_i
            << ", \"P_hat\": " << r.P_hat
            << ", \"SE_cluster\": " << r.SE_cluster
            << ", \"SE_naive\": " << r.SE_naive
            << ", \"sigma_b2\": " << r.sigma_b2
            << ", \"sigma_w2\": " << r.sigma_w2
            << ", \"median_rul\": " << r.median_rul
            << ", \"rul_p05\": " << r.rul_p05
            << ", \"rul_p95\": " << r.rul_p95
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();

    // Check if pilot_csv exists; if not, write header
    bool write_header = false;
    {
        std::ifstream fchk(pilot_csv);
        if (!fchk.good()) write_header = true;
    }
    std::ofstream csv(pilot_csv, std::ios::app);
    if (write_header) {
        csv << "variant,fleet_size,Nx,Nu,threads,wall_time_sec,particle_steps_per_sec,c_x_sec,c_u_sec\n";
    }
    std::string variant = (num_threads == 1) ? "B0_Sequential" : "B1_OpenMP";
    csv << variant << "," << fleet.size() << "," << Nx << "," << Nu << "," 
        << num_threads << "," << total_elapsed_wall << "," << steps_per_sec << ","
        << c_x << "," << c_u << "\n";
    csv.close();

    std::cout << "Saved results to " << output_path << "\n";
    std::cout << "Appended timing to " << pilot_csv << "\n";

    return 0;
}

