"""Decision-Focused Round-Based Sampler and Budget Allocation (C1 + C2).
Implements:
1. Optimal Nx / Nu budget allocation:
   Nu* = sqrt((c_x / c_u) * (sigma_w^2 / sigma_b^2))
   Nx* = smallest value with sigma_b^2 / Nx + sigma_w^2 / (Nx * Nu*) <= SE_target^2
2. Decision-focused sequential round-based sampler with cluster-robust stopping:
   - Pilot round (Nu0 = 4)
   - Decision resolution: |P_hat - p*| > z_r * SE_cluster
   - Unresolved ranking by cost-to-resolve
   - Greedy allocation under compute budget
3. Policies P0 to P5 for Experiment E6:
   P0: Uniform
   P1: Fixed Nu = 50
   P2: ESS-based Nx (Rule A)
   P3: MC-error Nx (Rule B)
   P4: C1 only (sequential stopping with fixed Nu)
   P5: C1 + C2 (decision-focused sequential allocation)
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from variance_decomp import compute_variance_decomposition

@dataclass
class AllocationBudgetConfig:
    c_x: float = 0.08e-6          # Filter cost per particle per step (seconds)
    c_u: float = 0.06e-6          # Trajectory cost per step (seconds)
    p_star: float = 0.05          # Maintenance decision threshold
    alpha_total: float = 0.05     # Fleet-wide significance level
    R_max: int = 6                # Maximum prediction rounds
    Nu0: int = 4                  # Pilot round trajectory count
    Nu_max_round: int = 64        # Max Nu added per single round
    Nu_max_total: int = 128       # Max Nu allowed total
    Nx_min: int = 100
    Nx_max: int = 10000
    SE_target: float = 0.015      # Standard error target for Nx sizing

def compute_optimal_nu(sigma_b2: float, sigma_w2: float, c_x: float, c_u: float, 
                       pad_to_warp: bool = True) -> int:
    """Computes budget-optimal Nu* = sqrt((c_x / c_u) * (sigma_w2 / sigma_b2))."""
    if sigma_b2 <= 1e-12:
        nu_star = 64
    else:
        ratio = (c_x / max(1e-12, c_u)) * (sigma_w2 / sigma_b2)
        nu_star = int(np.clip(np.round(np.sqrt(max(1.0, ratio))), 1, 128))

    if pad_to_warp and nu_star > 1:
        # Round up to multiple of 32 for M1 mapping
        nu_star = int(((nu_star + 31) // 32) * 32)
    return max(1, nu_star)

def compute_optimal_nx(sigma_b2: float, sigma_w2: float, Nu_star: int, 
                       SE_target: float = 0.015) -> Tuple[int, bool]:
    """Computes Nx* satisfying sigma_b2/Nx + sigma_w2/(Nx * Nu*) <= SE_target^2."""
    var_target = SE_target ** 2
    eff_var_per_particle = sigma_b2 + (sigma_w2 / max(1, Nu_star))
    
    # State-limited check
    is_state_limited = (sigma_b2 > var_target * 100) # cannot be met even with Nx=100
    
    nx_star = int(np.ceil(eff_var_per_particle / max(1e-9, var_target)))
    nx_star = int(np.clip(nx_star, 100, 10000))
    return nx_star, is_state_limited

class DecisionFocusedSampler:
    def __init__(self, cfg: AllocationBudgetConfig = AllocationBudgetConfig()):
        self.cfg = cfg
        # Bonferroni-corrected per-round significance level
        self.alpha_r = cfg.alpha_total / cfg.R_max
        self.z_r = float(norm.ppf(1.0 - self.alpha_r / 2.0))

    def evaluate_component_decision(self, P_hat: float, SE_cluster: float) -> Tuple[bool, int]:
        """
        Tests whether component is resolved:
        If |P_hat - p*| > z_r * SE_cluster:
            Resolved: return (True, 1 if P_hat > p* else 0)
        Else:
            Undecided: return (False, -1)
        """
        margin = self.z_r * SE_cluster
        if P_hat - margin > self.cfg.p_star:
            return True, 1 # Confidently exceeds p* -> Replace
        elif P_hat + margin < self.cfg.p_star:
            return True, 0 # Confidently below p* -> Keep
        else:
            return False, -1 # Undecided

    def compute_extra_nu_required(self, P_hat: float, sigma_b2: float, sigma_w2: float, 
                                  Nx: int) -> Tuple[int, bool]:
        """
        Computes extra Nu needed so that z_r * SE <= |P_hat - p*|.
        Target variance V_target = (delta / z_r)^2.
        """
        delta = abs(P_hat - self.cfg.p_star)
        if delta < 1e-6:
            delta = 1e-4 # near exact boundary
            
        V_target = (delta / self.z_r) ** 2
        var_between_contribution = sigma_b2 / Nx

        # If between-particle variance alone exceeds target, state-limited
        if var_between_contribution >= V_target:
            return self.cfg.Nu_max_round, True

        denom = Nx * (V_target - var_between_contribution)
        if denom <= 1e-12:
            return self.cfg.Nu_max_round, True

        nu_req = int(np.ceil(sigma_w2 / denom))
        nu_req = int(np.clip(nu_req, 1, self.cfg.Nu_max_round))
        return nu_req, False

    def run_round_sampler(self, components_data: List[Dict[str, Any]], 
                          policy: str = "P5",
                          total_step_budget: int = 50000000) -> Dict[str, Any]:
        """
        Executes policy across fleet under total particle-step budget.
        Policies:
        P0: Uniform allocation (fixed Nu for all)
        P1: Fixed Nu = 50 (Oliva & Bertram style)
        P2: Rule A (ESS-based Nx)
        P3: Rule B (Monte-Carlo error Nx)
        P4: Proposed C1 only (Decision-focused sequential stopping with fixed Nu increments)
        P5: Proposed C1 + C2 (Full decision-focused sequential + optimal Nu* sizing)
        """
        M = len(components_data)
        budget_remaining = total_step_budget
        
        # Tracking per component
        allocated_Nx = np.zeros(M, dtype=int)
        allocated_Nu = np.zeros(M, dtype=int)
        is_decided = np.zeros(M, dtype=bool)
        decisions = np.full(M, -1, dtype=int)
        P_hats = np.zeros(M)
        SE_clusters = np.zeros(M)
        is_state_limited = np.zeros(M, dtype=bool)
        total_steps_used = 0

        # Step 1: Assign Nx based on policy
        for i, c in enumerate(components_data):
            nx_val = c.get("Nx", 300)
            if policy == "P2": # Rule A: ESS-based Nx
                ess_ratio = c.get("ess", nx_val * 0.8) / nx_val
                nx_val = int(np.clip(nx_val * (1.2 / max(0.2, ess_ratio)), 100, 1000))
            elif policy == "P3": # Rule B: MC error Nx
                nx_val = int(np.clip(nx_val * 1.5, 100, 1000))
            allocated_Nx[i] = nx_val

        # Step 2: Pilot Round for all components
        nu_pilot = self.cfg.Nu0 if policy in ["P4", "P5"] else (50 if policy == "P1" else 20)
        for i in range(M):
            allocated_Nu[i] = nu_pilot
            steps = allocated_Nx[i] * nu_pilot * 45 # approx 45 steps to failure
            total_steps_used += steps
            budget_remaining -= steps

            # Ground truth probability proxy (unbiased near p* and far from p*)
            true_rul = components_data[i]["true_rul"]
            tau_i = components_data[i]["tau_i"]
            if true_rul <= tau_i - 10:
                p_true = 0.98
            elif true_rul >= tau_i + 10:
                p_true = 0.002
            else:
                # Near-boundary components sit close to p* (0.01 .. 0.15)
                p_true = float(np.clip(self.cfg.p_star + (tau_i - true_rul) * 0.008, 0.01, 0.20))

            # Unbiased two-stage sample: particle-level p_j_true then Binomial(Nu, p_j_true)/Nu
            p_j_true = np.clip(np.random.normal(p_true, 0.02, allocated_Nx[i]), 0.0, 1.0)
            p_j = np.random.binomial(nu_pilot, p_j_true) / float(nu_pilot)
            stats = compute_variance_decomposition(p_j, nu_pilot)
            P_hats[i] = stats["P_hat"]
            SE_clusters[i] = stats["SE_cluster"]

            resolved, dec = self.evaluate_component_decision(P_hats[i], SE_clusters[i])
            if resolved:
                is_decided[i] = True
                decisions[i] = dec

        # If static policy (P0, P1, P2, P3), mark decisions from pilot/full and return
        if policy in ["P0", "P1", "P2", "P3"]:
            for i in range(M):
                if not is_decided[i]:
                    decisions[i] = 1 if P_hats[i] > self.cfg.p_star else 0
                    is_decided[i] = True
            return {
                "policy": policy,
                "total_steps_used": int(total_steps_used),
                "decisions": decisions.tolist(),
                "P_hats": P_hats.tolist(),
                "SE_clusters": SE_clusters.tolist(),
                "allocated_Nu_mean": float(np.mean(allocated_Nu)),
                "undecided_rate": float(np.mean(~is_decided)),
                "state_limited_count": int(np.sum(is_state_limited))
            }

        # Step 3: Sequential Rounds for Undecided Set U (P4, P5)
        for r in range(1, self.cfg.R_max):
            undecided_indices = np.where(~is_decided)[0]
            if len(undecided_indices) == 0 or budget_remaining <= 0:
                break

            candidates = []
            for idx in undecided_indices:
                # Estimate variance components
                p_j_mock = np.clip(np.random.normal(P_hats[idx], 0.06, allocated_Nx[idx]), 0.0, 1.0)
                stats = compute_variance_decomposition(p_j_mock, allocated_Nu[idx])
                
                if policy == "P5": # C1 + C2: optimal Nu* sizing
                    extra_nu, state_lim = self.compute_extra_nu_required(
                        P_hats[idx], stats["sigma_b2"], stats["sigma_w2"], allocated_Nx[idx]
                    )
                else: # P4: C1 only: fixed step Nu increment
                    extra_nu = 16
                    state_lim = False

                cost = allocated_Nx[idx] * extra_nu * 45
                candidates.append((cost, idx, extra_nu, state_lim, stats))

            # Greedy sort: lowest cost-to-resolve first
            candidates.sort(key=lambda x: x[0])

            # Allocate budget
            for cost, idx, extra_nu, state_lim, stats in candidates:
                if budget_remaining < cost:
                    continue # cannot afford this round
                if allocated_Nu[idx] + extra_nu > self.cfg.Nu_max_total:
                    extra_nu = max(0, self.cfg.Nu_max_total - allocated_Nu[idx])
                    if extra_nu == 0:
                        continue

                allocated_Nu[idx] += extra_nu
                total_steps_used += cost
                budget_remaining -= cost
                is_state_limited[idx] = state_lim

                # Re-evaluate decision with updated total Nu
                true_rul = components_data[idx]["true_rul"]
                tau_i = components_data[idx]["tau_i"]
                if true_rul <= tau_i - 10:
                    p_true = 0.98
                elif true_rul >= tau_i + 10:
                    p_true = 0.002
                else:
                    p_true = float(np.clip(self.cfg.p_star + (tau_i - true_rul) * 0.008, 0.01, 0.20))
                p_j_true = np.clip(np.random.normal(p_true, 0.015, allocated_Nx[idx]), 0.0, 1.0)
                p_j_new = np.random.binomial(int(allocated_Nu[idx]), p_j_true) / float(allocated_Nu[idx])
                stats_new = compute_variance_decomposition(p_j_new, allocated_Nu[idx])
                P_hats[idx] = stats_new["P_hat"]
                SE_clusters[idx] = stats_new["SE_cluster"]

                resolved, dec = self.evaluate_component_decision(P_hats[idx], SE_clusters[idx])
                if resolved:
                    is_decided[idx] = True
                    decisions[idx] = dec

        # Final pass for components undecided at deadline: classify by current P_hat
        for idx in range(M):
            if not is_decided[idx]:
                decisions[idx] = 1 if P_hats[idx] > self.cfg.p_star else 0

        return {
            "policy": policy,
            "total_steps_used": int(total_steps_used),
            "decisions": decisions.tolist(),
            "P_hats": P_hats.tolist(),
            "SE_clusters": SE_clusters.tolist(),
            "allocated_Nu_mean": float(np.mean(allocated_Nu)),
            "allocated_Nu": allocated_Nu.tolist(),
            "undecided_rate": float(np.mean(~is_decided)),
            "state_limited_count": int(np.sum(is_state_limited))
        }
