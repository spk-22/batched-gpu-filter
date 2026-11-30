"""Evaluation metrics for Prognostics and Decision Allocation.
Implements:
1. RUL accuracy metrics (RMSE, MAE, Mean Error, alpha-lambda compliance)
2. Decision error metrics (False Positives, False Negatives, Overall Decision Error vs reference)
3. Confidence Interval coverage (Cluster-robust vs Naive)
"""

import numpy as np

def compute_rul_metrics(rul_pred: np.ndarray, rul_true: np.ndarray, alpha: float = 0.20) -> dict:
    rul_pred = np.asarray(rul_pred)
    rul_true = np.asarray(rul_true)
    
    errors = rul_pred - rul_true
    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))
    bias = np.mean(errors)
    
    # Alpha-lambda metric: fraction within +/- alpha * true_rul
    lower_bound = (1.0 - alpha) * rul_true
    upper_bound = (1.0 + alpha) * rul_true
    within_alpha = np.mean((rul_pred >= lower_bound) & (rul_pred <= upper_bound))
    
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "bias": float(bias),
        "alpha_accuracy": float(within_alpha)
    }

def compute_decision_metrics(p_pred: np.ndarray, p_ref: np.ndarray, p_star: float) -> dict:
    p_pred = np.asarray(p_pred)
    p_ref = np.asarray(p_ref)
    
    d_pred = (p_pred > p_star).astype(int)
    d_ref = (p_ref > p_star).astype(int)
    
    total = len(d_ref)
    decision_errors = np.sum(d_pred != d_ref)
    decision_error_rate = float(decision_errors / max(1, total))
    
    # False Positive: ref == 0, but pred == 1
    neg_mask = (d_ref == 0)
    fp = np.sum((d_pred == 1) & neg_mask)
    fpr = float(fp / np.sum(neg_mask)) if np.sum(neg_mask) > 0 else 0.0
    
    # False Negative: ref == 1, but pred == 0
    pos_mask = (d_ref == 1)
    fn = np.sum((d_pred == 0) & pos_mask)
    fnr = float(fn / np.sum(pos_mask)) if np.sum(pos_mask) > 0 else 0.0
    
    return {
        "decision_errors": int(decision_errors),
        "decision_error_rate": decision_error_rate,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "num_positive_ref": int(np.sum(pos_mask)),
        "num_negative_ref": int(np.sum(neg_mask))
    }

def compute_coverage(p_pred: np.ndarray, se: np.ndarray, p_ref: np.ndarray, z: float = 1.96) -> float:
    p_pred = np.asarray(p_pred)
    se = np.asarray(se)
    p_ref = np.asarray(p_ref)
    
    ci_lower = np.maximum(0.0, p_pred - z * se)
    ci_upper = np.minimum(1.0, p_pred + z * se)
    
    covered = (p_ref >= ci_lower) & (p_ref <= ci_upper)
    return float(np.mean(covered))

def test_metrics_on_toy_case():
    print("Testing metrics on toy test case...")
    # Toy true and predicted RUL
    rul_true = np.array([50.0, 100.0, 20.0, 80.0, 10.0])
    rul_pred = np.array([48.0, 105.0, 22.0, 75.0, 12.0])
    
    rul_res = compute_rul_metrics(rul_pred, rul_true, alpha=0.20)
    assert rul_res["rmse"] > 0
    assert rul_res["alpha_accuracy"] == 1.0
    print(f"  [PASS] Toy RUL metrics: RMSE={rul_res['rmse']:.3f}, MAE={rul_res['mae']:.3f}")
    
    # Toy probabilities vs reference
    p_ref = np.array([0.02, 0.08, 0.95, 0.04, 0.12])
    p_pred = np.array([0.01, 0.09, 0.93, 0.06, 0.11]) # component 3 (0.04 vs 0.06) flips at p*=0.05
    
    dec_res = compute_decision_metrics(p_pred, p_ref, p_star=0.05)
    assert dec_res["decision_errors"] == 1
    print(f"  [PASS] Toy Decision metrics: Error rate={dec_res['decision_error_rate']:.2f}, FP={dec_res['false_positive_rate']:.2f}")

    se_cluster = np.array([0.02, 0.03, 0.04, 0.03, 0.03])
    cov = compute_coverage(p_pred, se_cluster, p_ref)
    assert cov == 1.0
    print(f"  [PASS] Toy Coverage: {cov*100:.1f}%")
    print("All toy metric tests passed!")

if __name__ == "__main__":
    test_metrics_on_toy_case()

