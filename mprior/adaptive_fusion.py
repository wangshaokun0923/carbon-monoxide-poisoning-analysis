"""
Adaptive probability-fusion utilities
"""
import numpy as np
from typing import Union
import warnings
warnings.filterwarnings('ignore')

from .config import get_config
from .domain_adaptation import compute_domain_shift


class AdaptiveFusion:
    """Adaptive fusion-weight estimation"""
    
    def __init__(self, config=None):
        """
        Initialize adaptive fusion
        
        Args:
            config: Configuration object
        """
        self.config = config if config is not None else get_config()
        self.lambda_config = self.config.adaptive_lambda_config
        
        self.lambda_value = None
        self.shift_score = None
        self.method = self.lambda_config['method']
    
    def compute_adaptive_lambda(self, X_local: np.ndarray, X_teacher: np.ndarray,
                               method: str = None) -> float:
        """
        Estimate lambda from measured domain shift
        
        Larger domain shift lowers lambda, giving more weight to the Local model.
        
        Args:
            X_local: Local-domain features
            X_teacher: Teacher-domain features
            method: Computation method
        
        Returns:
            lambda_value: Adaptive lambda value
        """
        if method is None:
            method = self.method
        
        # Measure domain shift
        shift_score = compute_domain_shift(X_local, X_teacher, method=method)
        self.shift_score = shift_score
        
        # Compute lambda
        # Formula: lambda = max_lambda * (1 - shift_score)
        max_lambda = self.lambda_config['max_value']
        min_lambda = self.lambda_config['min_value']
        coef = self.lambda_config['shift_coefficient']
        
        lambda_value = max_lambda * (1 - coef * shift_score)
        lambda_value = max(min_lambda, lambda_value)
        
        self.lambda_value = lambda_value
        
        return float(lambda_value)
    
    def fuse_predictions(self, p_local: np.ndarray, p_teacher: np.ndarray,
                        lambda_value: float = None) -> np.ndarray:
        """
        Fuse Local and Teacher predicted probabilities
        
        Args:
            p_local: Local-model predicted probabilities
            p_teacher: Teacher-model predicted probabilities
            lambda_value: Fusion weight; None uses the previously estimated value
        
        Returns:
            p_fused: Fused predicted probabilities
        """
        if lambda_value is None:
            if self.lambda_value is None:
                raise ValueError("Lambda not computed. Call compute_adaptive_lambda first or provide lambda_value.")
            lambda_value = self.lambda_value
        
        # Fusion formula: p_final = (1 - lambda) * p_local + lambda * p_teacher
        p_fused = (1 - lambda_value) * p_local + lambda_value * p_teacher
        
        return p_fused
    
    def compute_sample_level_lambda(self, p_local: np.ndarray, p_teacher: np.ndarray,
                                   method: str = 'confidence') -> np.ndarray:
        """
        Compute sample-level adaptive lambda values
        
        Args:
            p_local: Local-model predicted probabilities
            p_teacher: Teacher-model predicted probabilities
            method: Computation method ['confidence', 'entropy', 'disagreement']
        
        Returns:
            lambda_array: Per-sample lambda values
        """
        n = len(p_local)
        
        if method == 'confidence':
            # Use Local-model confidence
            confidence = np.abs(p_local - 0.5) * 2  # 0~1
            # High Local confidence lowers lambda.
            lambda_array = self.lambda_config['max_value'] * (1 - confidence)
            
        elif method == 'entropy':
            # Use predictive entropy
            def entropy(p):
                p_clip = np.clip(p, 1e-10, 1 - 1e-10)
                return -p_clip * np.log(p_clip) - (1 - p_clip) * np.log(1 - p_clip)
            
            local_entropy = entropy(p_local)
            teacher_entropy = entropy(p_teacher)
            
            # High Local entropy and low Teacher entropy shifts weight toward Teacher.
            lambda_array = np.clip(
                local_entropy / (local_entropy + teacher_entropy + 1e-10), 
                0, 
                self.lambda_config['max_value']
            )
            
        elif method == 'disagreement':
            # Use Local/Teacher disagreement
            disagreement = np.abs(p_local - p_teacher)
            # Large disagreement lowers lambda for a conservative fusion.
            lambda_array = self.lambda_config['max_value'] * (1 - disagreement)
            
        else:
            lambda_array = np.ones(n) * self.lambda_config['max_value'] * 0.5
        
        # Clip values to the configured range
        lambda_array = np.clip(lambda_array, self.lambda_config['min_value'], self.lambda_config['max_value'])
        
        return lambda_array
    
    def fuse_predictions_adaptive(self, p_local: np.ndarray, p_teacher: np.ndarray,
                                 method: str = 'confidence') -> np.ndarray:
        """
        Fuse predictions with sample-level adaptive weights
        
        Args:
            p_local: Local-model predicted probabilities
            p_teacher: Teacher-model predicted probabilities
            method: Adaptive method
        
        Returns:
            p_fused: Fused predicted probabilities
        """
        lambda_array = self.compute_sample_level_lambda(p_local, p_teacher, method)
        p_fused = (1 - lambda_array) * p_local + lambda_array * p_teacher
        
        return p_fused
    
    def get_stats(self) -> dict:
        """
        Return fusion summary statistics
        
        Returns:
            stats: Statistics dictionary
        """
        return {
            'lambda_value': self.lambda_value,
            'shift_score': self.shift_score,
            'method': self.method,
            'min_lambda': self.lambda_config['min_value'],
            'max_lambda': self.lambda_config['max_value']
        }


def grid_search_lambda(p_local: np.ndarray, p_teacher: np.ndarray, 
                      y_true: np.ndarray, lambda_grid: np.ndarray = None) -> dict:
    """
    Grid-search the best lambda
    
    Args:
        p_local: Local-model predicted probabilities
        p_teacher: Teacher-model predicted probabilities
        y_true: Ground-truth labels
        lambda_grid: Lambda search grid
    
    Returns:
        results: Search results
    """
    from sklearn.metrics import roc_auc_score
    
    if lambda_grid is None:
        lambda_grid = np.arange(0, 0.35, 0.05)
    
    results = []
    best_lambda = 0
    best_auc = 0
    
    for lam in lambda_grid:
        p_fused = (1 - lam) * p_local + lam * p_teacher
        auc = roc_auc_score(y_true, p_fused)
        
        results.append({
            'lambda': float(lam),
            'auc': float(auc)
        })
        
        if auc > best_auc:
            best_auc = auc
            best_lambda = lam
    
    return {
        'best_lambda': float(best_lambda),
        'best_auc': float(best_auc),
        'all_results': results
    }


