"""
Domain-adaptation and domain-shift metrics
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import sqrtm
from typing import Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from .config import get_config


def compute_mmd_distance(X_source: np.ndarray, X_target: np.ndarray, 
                        kernel: str = 'rbf', gamma: float = None) -> float:
    """
    Compute maximum mean discrepancy (MMD)
    
    Args:
        X_source: Source-domain features
        X_target: Target-domain features
        kernel: Kernel type
        gamma: RBF-kernel gamma parameter
    
    Returns:
        mmd: MMD distance
    """
    n_source = X_source.shape[0]
    n_target = X_target.shape[0]
    
    if gamma is None:
        gamma = 1.0 / X_source.shape[1]
    
    # Compute kernel matrices
    K_ss = rbf_kernel(X_source, X_source, gamma=gamma)
    K_tt = rbf_kernel(X_target, X_target, gamma=gamma)
    K_st = rbf_kernel(X_source, X_target, gamma=gamma)
    
    # Compute squared MMD
    mmd_squared = (K_ss.sum() / (n_source * n_source) + 
                   K_tt.sum() / (n_target * n_target) - 
                   2 * K_st.sum() / (n_source * n_target))
    
    # non-negative MMD distance
    mmd = np.sqrt(max(0, mmd_squared))
    
    return float(mmd)


def coral_transform(X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
    """
    CORAL (correlation alignment) domain adaptation
    Align source-domain features to the target-domain covariance structure
    
    Args:
        X_source: Source-domain features
        X_target: Target-domain features
    
    Returns:
        X_source_aligned: aligned source-domain features
    """
    # Ensure feature dimensions match
    min_dim = min(X_source.shape[1], X_target.shape[1])
    X_source = X_source[:, :min_dim]
    X_target = X_target[:, :min_dim]
    
    n_s = X_source.shape[0]
    n_t = X_target.shape[0]
    
    # Center features
    X_s_centered = X_source - X_source.mean(axis=0)
    X_t_centered = X_target - X_target.mean(axis=0)
    
    # Compute covariance matrices
    C_s = (X_s_centered.T @ X_s_centered) / (n_s - 1) + np.eye(min_dim) * 1e-6
    C_t = (X_t_centered.T @ X_t_centered) / (n_t - 1) + np.eye(min_dim) * 1e-6
    
    try:
        # Compute whitening and recoloring transforms
        C_s_sqrt_inv = np.linalg.inv(sqrtm(C_s).real)
        C_t_sqrt = sqrtm(C_t).real
        
        # Transformation matrix
        A = C_s_sqrt_inv @ C_t_sqrt
        
        # Apply transform
        X_source_aligned = X_s_centered @ A + X_target.mean(axis=0)
        
        # Check for NaN values
        if np.isnan(X_source_aligned).any():
            print("Warning: CORAL produced NaN, returning original")
            return X_source
        
        return X_source_aligned
        
    except Exception as e:
        print(f"Warning: CORAL transform failed: {e}, returning original")
        return X_source


def compute_instance_weights(X_source: np.ndarray, X_target: np.ndarray,
                             method: str = 'density_ratio') -> np.ndarray:
    """
    Compute instance weights for transfer learning
    
    Args:
        X_source: Source-domain features
        X_target: Target-domain features
        method: Weighting method ['density_ratio', 'mmd']
    
    Returns:
        weights: Source-sample weights
    """
    n_s = X_source.shape[0]
    
    # Ensure feature dimensions match
    min_dim = min(X_source.shape[1], X_target.shape[1])
    X_source_aligned = X_source[:, :min_dim]
    X_target_aligned = X_target[:, :min_dim]
    
    if method == 'density_ratio':
        # Use distance to the target-domain centroid
        target_center = X_target_aligned.mean(axis=0)
        distances = np.linalg.norm(X_source_aligned - target_center, axis=1)
        
        # Closer source samples receive larger Gaussian weights.
        sigma = np.median(distances) + 1e-6
        weights = np.exp(-distances**2 / (2 * sigma**2))
        
        # Normalize values
        weights = weights / weights.sum() * n_s
        
    elif method == 'mmd':
        # Use MMD-style similarity weights
        gamma = 1.0 / min_dim
        K_st = rbf_kernel(X_source_aligned, X_target_aligned, gamma=gamma)
        
        # Mean similarity from each source sample to the target domain
        similarity = K_st.mean(axis=1)
        weights = similarity / similarity.sum() * n_s
        
    else:
        weights = np.ones(n_s)
    
    return weights


def compute_domain_shift(X_source: np.ndarray, X_target: np.ndarray,
                        method: str = 'mmd') -> float:
    """
    Measure domain shift
    
    Args:
        X_source: Source-domain features
        X_target: Target-domain features
        method: Metric method ['mmd', 'mean_diff']
    
    Returns:
        shift_score: Shift score; larger values indicate greater shift
    """
    if method == 'mmd':
        # Use MMD distance
        mmd = compute_mmd_distance(X_source, X_target)
        # Heuristically rescale to 0-1
        shift_score = min(1.0, mmd / 0.5)
        
    elif method == 'mean_diff':
        # Use mean-difference distance
        mean_s = X_source.mean(axis=0)
        mean_t = X_target.mean(axis=0)
        diff = np.linalg.norm(mean_s - mean_t)
        
        # Normalize values
        scale = np.linalg.norm(mean_t) + 1e-6
        shift_score = min(1.0, diff / scale)
        
    else:
        shift_score = 0.5  # Default value
    
    return float(shift_score)


class DomainAdaptation:
    """Domain-adaptation helper"""
    
    def __init__(self, config=None):
        """
        Initialize domain adaptation
        
        Args:
            config: Configuration object
        """
        self.config = config if config is not None else get_config()
        self.da_config = self.config.adaptive_domain_config
        
        self.method = None
        self.shift_score = None
        self.weights = None
    
    def auto_select_method(self, X_source: np.ndarray, X_target: np.ndarray) -> str:
        """
        Automatically select a domain-adaptation method
        
        Args:
            X_source: Source-domain features
            X_target: Target-domain features
        
        Returns:
            method: Selected method name
        """
        # Measure domain shift
        shift_score = compute_domain_shift(X_source, X_target, method='mmd')
        self.shift_score = shift_score
        
        # Select a method from shift thresholds
        thresholds = self.da_config['shift_thresholds']
        
        if shift_score < thresholds['low']:
            method = 'none'
        elif shift_score < thresholds['high']:
            method = 'instance_weight'
        else:
            method = 'coral'
        
        return method
    
    def apply(self, X_source: np.ndarray, X_target: np.ndarray,
             method: str = None) -> Tuple[np.ndarray, Union[np.ndarray, None]]:
        """
        Apply domain adaptation
        
        Args:
            X_source: Source-domain features
            X_target: Target-domain features
            method: Domain-adaptation method; None triggers automatic selection
        
        Returns:
            X_source_adapted: adapted source-domain features
            sample_weights: Sample weights, if instance weighting is used
        """
        if method is None:
            method = self.auto_select_method(X_source, X_target)
        
        self.method = method
        sample_weights = None
        
        if method == 'none':
            X_source_adapted = X_source
            
        elif method == 'coral':
            X_source_adapted = coral_transform(X_source, X_target)
            
        elif method == 'instance_weight':
            X_source_adapted = X_source
            sample_weights = compute_instance_weights(X_source, X_target)
            self.weights = sample_weights
            
        elif method == 'mmd':
            # MMD-style alignment using the CORAL transform
            X_source_adapted = coral_transform(X_source, X_target)
            
        else:
            print(f"Warning: Unknown method '{method}', using 'none'")
            X_source_adapted = X_source
        
        return X_source_adapted, sample_weights
    
    def get_stats(self) -> dict:
        """
        Return domain-adaptation summary statistics
        
        Returns:
            stats: Statistics dictionary
        """
        return {
            'method': self.method,
            'shift_score': self.shift_score,
            'has_weights': self.weights is not None,
            'n_samples_with_weights': len(self.weights) if self.weights is not None else 0
        }


