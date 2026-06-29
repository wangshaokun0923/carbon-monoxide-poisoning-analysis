"""
Probability calibration utilities
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


def platt_calibration(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[np.ndarray, object]:
    """
    Platt-scaling calibration
    
    Args:
        y_true: Ground-truth labels
        y_pred_proba: Predicted probabilities
    
    Returns:
        calibrated_proba: Calibrated probabilities
        calibrator: Fitted calibrator
    """
    # Fit logistic regression for calibration
    calibrator = LogisticRegression()
    calibrator.fit(y_pred_proba.reshape(-1, 1), y_true)
    
    calibrated_proba = calibrator.predict_proba(y_pred_proba.reshape(-1, 1))[:, 1]
    
    return calibrated_proba, calibrator


def isotonic_calibration(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[np.ndarray, object]:
    """
    Isotonic-regression calibration
    
    Args:
        y_true: Ground-truth labels
        y_pred_proba: Predicted probabilities
    
    Returns:
        calibrated_proba: Calibrated probabilities
        calibrator: Fitted calibrator
    """
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(y_pred_proba, y_true)
    
    calibrated_proba = calibrator.predict(y_pred_proba)
    
    return calibrated_proba, calibrator


def apply_calibration(y_train: np.ndarray, y_train_proba: np.ndarray,
                     y_test_proba: np.ndarray, method: str = 'isotonic') -> np.ndarray:
    """
    Apply probability calibration
    
    Args:
        y_train: Training labels
        y_train_proba: Training predicted probabilities
        y_test_proba: Test predicted probabilities
        method: Calibration method ['platt', 'isotonic', 'none']
    
    Returns:
        y_test_calibrated: Calibrated test probabilities
    """
    if method == 'none':
        return y_test_proba
    
    elif method == 'platt':
        _, calibrator = platt_calibration(y_train, y_train_proba)
        y_test_calibrated = calibrator.predict_proba(y_test_proba.reshape(-1, 1))[:, 1]
        
    elif method == 'isotonic':
        _, calibrator = isotonic_calibration(y_train, y_train_proba)
        y_test_calibrated = calibrator.predict(y_test_proba)
        
    else:
        print(f"Warning: Unknown calibration method '{method}', returning original probabilities")
        y_test_calibrated = y_test_proba
    
    return y_test_calibrated


def evaluate_calibration(y_true: np.ndarray, y_pred_proba: np.ndarray, n_bins: int = 10) -> dict:
    """
    Evaluate calibration quality
    
    Args:
        y_true: Ground-truth labels
        y_pred_proba: Predicted probabilities
        n_bins: Number of bins
    
    Returns:
        metrics: Calibration metrics
    """
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss
    
    # Compute Brier score
    brier = brier_score_loss(y_true, y_pred_proba)
    
    # Compute expected calibration error (ECE)
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=n_bins, strategy='uniform')
        
        # ECE
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            bin_mask = (y_pred_proba >= bin_boundaries[i]) & (y_pred_proba < bin_boundaries[i + 1])
            if bin_mask.sum() > 0:
                bin_accuracy = y_true[bin_mask].mean()
                bin_confidence = y_pred_proba[bin_mask].mean()
                ece += bin_mask.sum() * np.abs(bin_accuracy - bin_confidence)
        ece /= len(y_true)
        
        # MCE (Maximum Calibration Error)
        mce = max(np.abs(prob_true - prob_pred)) if len(prob_true) > 0 else 0.0
        
    except:
        ece = 0.0
        mce = 0.0
    
    return {
        'brier_score': float(brier),
        'ece': float(ece),
        'mce': float(mce)
    }


