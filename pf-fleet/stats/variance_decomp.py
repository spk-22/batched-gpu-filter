"""Variance Decomposition and Cluster-Robust Statistics.
Implements Two-Stage ANOVA Nested Simulation formulas:
- Between-particle variance (sigma_b^2)
- Within-particle variance (sigma_w^2)
- Cluster-robust standard error (SE_cluster)
- Naive standard error (SE_naive)
- Continuity corrections
"""

import numpy as np

def compute_variance_decomposition(p_j: np.ndarray, Nu: int, eps: float = 1e-12):
    """
    Args:
        p_j: (Nx,) array of particle-level failure fractions across Nu trajectories
        Nu: integer, number of future trajectories per state particle
    Returns:
        dict containing P_hat, sigma_b2, sigma_w2, SE_cluster, SE_naive, MS_between, MS_within
    """
    Nx = len(p_j)
    if Nx < 2:
        P_hat = float(np.mean(p_j)) if Nx > 0 else 0.0
        return {
            "P_hat": P_hat,
            "sigma_b2": 0.0,
            "sigma_w2": 0.0,
            "SE_cluster": 0.0,
            "SE_naive": 0.0,
            "MS_between": 0.0,
            "MS_within": 0.0
        }
        
    P_hat = float(np.mean(p_j))
    var_pj = float(np.var(p_j, ddof=1))
    
    MS_between = Nu * var_pj
    
    if Nu > 1:
        # Unbiased within-particle variance: p_j * (1 - p_j) * Nu / (Nu - 1)
        within_per_particle = (p_j * (1.0 - p_j) * Nu) / (Nu - 1)
        MS_within = float(np.mean(within_per_particle))
        sigma_w2 = MS_within
        sigma_b2 = max(eps, (MS_between - MS_within) / Nu)
    else:
        # Nu = 1 edge case
        MS_within = 0.0
        sigma_w2 = 0.0
        sigma_b2 = max(eps, var_pj)
        
    SE_cluster = np.sqrt(max(0.0, var_pj / Nx))
    SE_naive = np.sqrt(max(0.0, (P_hat * (1.0 - P_hat)) / max(1, Nx * Nu)))
    
    # Continuity correction for extreme cases P_hat in {0, 1}
    if SE_cluster < 1e-7:
        # Wilson-style half-count pseudo-variance
        p_adj = (np.sum(p_j * Nu) + 0.5) / (Nx * Nu + 1.0)
        SE_cluster = np.sqrt(p_adj * (1.0 - p_adj) / Nx)
        
    return {
        "P_hat": P_hat,
        "sigma_b2": float(sigma_b2),
        "sigma_w2": float(sigma_w2),
        "SE_cluster": float(SE_cluster),
        "SE_naive": float(SE_naive),
        "MS_between": float(MS_between),
        "MS_within": float(MS_within)
    }

