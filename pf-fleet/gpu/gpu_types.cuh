#ifndef PF_FLEET_GPU_TYPES_CUH
#define PF_FLEET_GPU_TYPES_CUH

#include <cstdint>

namespace pf_gpu {

enum FamilyId {
    FAMILY_BATTERY = 0,
    FAMILY_BEARING = 1,
    FAMILY_TURBOFAN = 2,
    FAMILY_CRACK = 3
};

enum MappingVariant {
    MAP_M1 = 0, // Warp lanes = Nu trajectories of one state particle
    MAP_M2 = 1  // Warp lanes = distinct state particles
};

enum BatchVariant {
    BATCH_G0 = 0, // One kernel launch per component
    BATCH_G1 = 1  // One batched launch per component family
};

// Model parameters stored in constant memory
struct DeviceModelParams {
    int family_id;
    double threshold;
    int is_lower_threshold; // 1 if state <= threshold is failure, 0 if state >= threshold
    double dt;
    double process_noise_std[2];
    double measurement_noise_std;
    double default_state[2];
};

// Component metadata on device
struct DeviceComponentMeta {
    int id;
    int family_id;
    int eval_time;
    int eol_true;
    int true_rul;
    int tau_i;
    double p_star;
    int offset_Nx;       // Starting index in global particles SoA array
    int Nx;              // State particles count
    int Nu;              // Trajectory count per particle
    int mission_id;
    double initial_state[2];
    double process_noise_std[2];
    double measurement_noise_std;
    double threshold;
    int is_lower_threshold;
    double dt;
};

// Output statistics per component from prediction aggregation
struct DeviceComponentStats {
    int id;
    double P_hat;
    double sigma_b2;
    double sigma_w2;
    double SE_cluster;
    double SE_naive;
    double median_rul;
    double rul_p05;
    double rul_p95;
    int is_state_limited;
    int is_decided;      // 1 if decision resolved, 0 if undecided
    int decision;        // 1 if replace (P_hat > p*), 0 if keep
};

// Structure of Arrays (SoA) layout for particle filter
struct DeviceFilterSoA {
    double* state_x0;    // [Total_Nx]
    double* state_x1;    // [Total_Nx]
    double* weights;     // [Total_Nx]
    double* scratch_x0;  // Resampling scratch buffer [Total_Nx]
    double* scratch_x1;  // Resampling scratch buffer [Total_Nx]
    double* ess_out;     // [Num_Components]
    double* sum_w_out;   // [Num_Components]
};

// Structure of Arrays (SoA) layout for prediction aggregation
struct DevicePredictSoA {
    double* p_j;         // [Total_Nx] failure rate per state particle
    int* ruls;           // [Total_Nx * Max_Nu] trajectory RULs for percentiles
    DeviceComponentStats* stats; // [Num_Components]
};

} // namespace pf_gpu

#endif // PF_FLEET_GPU_TYPES_CUH
