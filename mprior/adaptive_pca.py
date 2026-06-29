"""
Adaptive PCA dimension-selection utilities
"""
import numpy as np
from sklearn.decomposition import PCA
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')

from .config import get_config


class AdaptivePCA:
    """Adaptive PCA dimension selection"""
    
    def __init__(self, config=None):
        """
        Initialize adaptive PCA
        
        Args:
            config: Configuration object
        """
        self.config = config if config is not None else get_config()
        
        # Read configuration
        pca_config = self.config.adaptive_pca_config
        self.variance_threshold = pca_config['variance_threshold']
        self.min_dim = pca_config['min_dim']
        self.max_dim = pca_config['max_dim']
        
        self.pca = None
        self.selected_dim = None
        self.explained_variance_ratio = None
    
    def auto_select_dim(self, embeddings: np.ndarray) -> int:
        """
        Automatically select the PCA dimension
        
        Args:
            embeddings: Text-embedding matrix
        
        Returns:
            optimal_dim: Selected dimension
        """
        # Fit a full PCA first
        full_pca = PCA(random_state=self.config.random_state)
        full_pca.fit(embeddings)
        
        # Compute cumulative explained variance
        cumsum = np.cumsum(full_pca.explained_variance_ratio_)
        
        # Find the smallest dimension reaching the threshold
        optimal_dim = np.argmax(cumsum >= self.variance_threshold) + 1
        
        # Apply configured bounds
        optimal_dim = max(self.min_dim, min(optimal_dim, self.max_dim))
        
        # Do not exceed the available rank
        optimal_dim = min(optimal_dim, embeddings.shape[1], embeddings.shape[0])
        
        return optimal_dim
    
    def fit(self, embeddings: np.ndarray, n_components: int = None):
        """
        Fit PCA
        
        Args:
            embeddings: Text-embedding matrix
            n_components: Requested dimension; None triggers automatic selection
        """
        if n_components is None:
            # Select dimension automatically
            n_components = self.auto_select_dim(embeddings)
        
        self.selected_dim = n_components
        
        # Fit PCA
        self.pca = PCA(n_components=n_components, random_state=self.config.random_state)
        self.pca.fit(embeddings)
        
        self.explained_variance_ratio = self.pca.explained_variance_ratio_
        
        return self
    
    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Apply the fitted PCA transform
        
        Args:
            embeddings: Text-embedding matrix
        
        Returns:
            embeddings_pca: PCA-transformed embeddings
        """
        if self.pca is None:
            raise RuntimeError("PCA not fitted yet. Call fit() first.")
        
        return self.pca.transform(embeddings)
    
    def fit_transform(self, embeddings: np.ndarray, n_components: int = None) -> np.ndarray:
        """
        Fit and transform embeddings
        
        Args:
            embeddings: Text-embedding matrix
            n_components: Requested dimension; None triggers automatic selection
        
        Returns:
            embeddings_pca: PCA-transformed embeddings
        """
        self.fit(embeddings, n_components)
        return self.transform(embeddings)
    
    def get_stats(self) -> dict:
        """
        Return PCA summary statistics
        
        Returns:
            stats: Statistics dictionary
        """
        if self.pca is None:
            return {}
        
        return {
            'selected_dim': self.selected_dim,
            'total_variance_explained': float(np.sum(self.explained_variance_ratio)),
            'variance_per_component': self.explained_variance_ratio.tolist()[:10],  # first 10 components
            'method': 'auto' if self.selected_dim else 'manual'
        }
    
    def analyze_variance(self, embeddings: np.ndarray, max_components: int = None) -> dict:
        """
        Analyze explained variance across candidate dimensions
        
        Args:
            embeddings: Text-embedding matrix
            max_components: Maximum dimension to analyze
        
        Returns:
            analysis: Analysis dictionary
        """
        if max_components is None:
            max_components = min(self.max_dim, embeddings.shape[1], embeddings.shape[0])
        
        # Fit a full PCA
        full_pca = PCA(random_state=self.config.random_state)
        full_pca.fit(embeddings)
        
        # Compute cumulative variance across dimensions
        cumsum = np.cumsum(full_pca.explained_variance_ratio_)
        
        # Evaluate selected dimensions
        dims_to_check = [16, 32, 48, 64, 96, 128]
        dims_to_check = [d for d in dims_to_check if d <= max_components]
        
        variance_at_dims = {}
        for dim in dims_to_check:
            if dim <= len(cumsum):
                variance_at_dims[dim] = float(cumsum[dim-1])
        
        # Automatically selected dimension
        auto_dim = self.auto_select_dim(embeddings)
        
        return {
            'max_possible_components': embeddings.shape[1],
            'auto_selected_dim': auto_dim,
            'auto_selected_variance': float(cumsum[auto_dim-1]) if auto_dim <= len(cumsum) else None,
            'variance_at_specific_dims': variance_at_dims,
            'variance_threshold': self.variance_threshold
        }


def apply_adaptive_pca(embeddings_train: np.ndarray, 
                       embeddings_test: np.ndarray = None,
                       n_components: int = None,
                       config=None) -> Tuple[np.ndarray, np.ndarray, AdaptivePCA]:
    """
    Convenience wrapper for adaptive PCA
    
    Args:
        embeddings_train: Training embeddings
        embeddings_test: Optional test embeddings
        n_components: Requested dimension; None triggers automatic selection
        config: Configuration object
    
    Returns:
        train_pca: PCA-transformed training embeddings
        test_pca: PCA-transformed test embeddings, if provided
        pca_obj: Fitted PCA helper
    """
    pca_obj = AdaptivePCA(config)
    train_pca = pca_obj.fit_transform(embeddings_train, n_components)
    
    if embeddings_test is not None:
        test_pca = pca_obj.transform(embeddings_test)
    else:
        test_pca = None
    
    return train_pca, test_pca, pca_obj


