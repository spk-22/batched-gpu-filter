"""B2: Reference Python / Progpy-style Particle Filter and Monte Carlo Predictor.
Implements the NASA progpy interface structure:
- ParticleFilterStateEstimator (propagate, weight, resample)
- MonteCarloPredictor (project forward until threshold or horizon)
Runs on a subset of the fleet for correctness cross-validation against B0 and B1.
"""

import os
import sys
import json
import numpy as np
from dataclasses import dataclass

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "stats"))
from models import get_model_by_family
from variance_decomp import compute_variance_decomposition

class ProgPyParticleFilter:
    """Progpy-compatible Particle Filter State Estimator."""
    def __init__(self, model, num_particles=300):
        self.model = model
        self.num_particles = num_particles
        self.particles = np.zeros((num_particles, 2))
        self.weights = np.ones(num_particles) / num_particles

    def initialize(self, init_state, rng):
        noise = rng.normal(0, self.model.params.process_noise_std * 3.0, (self.num_particles, 2))
        self.particles = init_state + noise
        self.weights = np.ones(self.num_particles) / self.num_particles

    def estimate(self, observation, rng):
        # 1. Propagate
        w = rng.normal(0, self.model.params.process_noise_std, (self.num_particles, 2))
        for j in range(self.num_particles):
            self.particles[j] = self.model.step(self.particles[j], dt=self.model.params.dt, noise=w[j])

        # 2. Likelihood weighting
        sigma_m = self.model.params.measurement_noise_std
        diffs = observation - self.particles[:, 0]
        likelihood = np.exp(-0.5 * (diffs / sigma_m) ** 2) / (np.sqrt(2 * np.pi) * sigma_m) + 1e-300
        self.weights *= likelihood
        self.weights /= np.sum(self.weights)

        # 3. Systematic Resampling when ESS < N/2
        ess = 1.0 / np.sum(self.weights ** 2)
        if ess < self.num_particles / 2.0:
            self._systematic_resample(rng)

    def _systematic_resample(self, rng):
        N = self.num_particles
        u0 = rng.uniform(0.0, 1.0 / N)
        targets = u0 + np.arange(N) / N
        cumsum = np.cumsum(self.weights)
        idx = np.searchsorted(cumsum, targets)
        idx = np.clip(idx, 0, N - 1)
        self.particles = self.particles[idx].copy()
        self.weights = np.ones(N) / N

class ProgPyMonteCarloPredictor:
    """Progpy-compatible Monte Carlo Predictor."""
    def __init__(self, model):
        self.model = model

    def predict(self, particles, Nu=20, max_horizon=200, tau_i=50, rng=None):
        Nx = len(particles)
        p_j = np.zeros(Nx)
        all_ruls = []

        for j in range(Nx):
            fail_count = 0
            for k in range(Nu):
                s = particles[j].copy()
                rul = max_horizon
                for h in range(1, max_horizon + 1):
                    w = rng.normal(0, self.model.params.process_noise_std)
                    s = self.model.step(s, dt=self.model.params.dt, noise=w)
                    if self.model.is_failed(s):
                        rul = h
                        break
                all_ruls.append(rul)
                if rul <= tau_i:
                    fail_count += 1
            p_j[j] = fail_count / Nu

        stats = compute_variance_decomposition(p_j, Nu)
        all_ruls = np.sort(all_ruls)
        stats["median_rul"] = float(np.median(all_ruls))
        stats["rul_p05"] = float(np.percentile(all_ruls, 5))
        stats["rul_p95"] = float(np.percentile(all_ruls, 95))
        return stats

def run_b2_baseline(fleet_json="pf-fleet/fleet/fleet_100.json", num_components=10, Nx=300, Nu=20, seed=42):
    print(f"Running B2 Progpy-style Baseline on first {num_components} components (Nx={Nx}, Nu={Nu})...")
    with open(fleet_json, "r") as f:
        fleet = json.load(f)

    rng = np.random.default_rng(seed)
    results = []

    for comp in fleet["components"][:num_components]:
        model = get_model_by_family(comp["family_id"])
        pf = ProgPyParticleFilter(model, num_particles=Nx)
        pf.initialize(np.array(comp["initial_state"]), rng)

        for y in comp["observations"]:
            pf.estimate(y, rng)

        pred = ProgPyMonteCarloPredictor(model)
        stats = pred.predict(pf.particles, Nu=Nu, max_horizon=200, tau_i=comp["tau_i"], rng=rng)
        stats["id"] = comp["id"]
        stats["family_id"] = comp["family_id"]
        stats["true_rul"] = comp["true_rul"]
        stats["tau_i"] = comp["tau_i"]
        results.append(stats)
        print(f"  Comp {comp['id']} ({comp['family_name']}): True RUL={comp['true_rul']}, Pred Median RUL={stats['median_rul']}, P_hat={stats['P_hat']:.3f}, SE_cluster={stats['SE_cluster']:.4f}")

    out_path = "pf-fleet/cpu/results_b2_progpy.json"
    with open(out_path, "w") as f:
        json.dump({"Nx": Nx, "Nu": Nu, "results": results}, f, indent=2)
    print(f"B2 results saved to {out_path}")
    return results

if __name__ == "__main__":
    run_b2_baseline()

