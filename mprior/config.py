"""
Configuration loading utilities
"""
import yaml
from pathlib import Path
from typing import Dict, Any, List


class Config:
    """Configuration manager"""
    
    def __init__(self, config_path: str = None):
        """
        Load a YAML configuration file
        
        Args:
            config_path: Path to a YAML configuration file; defaults to configs/default.yaml
        """
        self.project_root = Path(__file__).resolve().parent.parent
        default_candidates = [
            self.project_root / 'configs' / 'default.yaml',
            self.project_root / 'config' / 'default_config.yaml'
        ]
        if config_path is None:
            for candidate in default_candidates:
                if candidate.exists():
                    config_path = candidate
                    break
        
        if config_path is None:
            raise FileNotFoundError("No default configuration file found under configs/default.yaml or config/default_config.yaml")
        
        self.config_path = Path(config_path).resolve()
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
        
        # Set base paths
        self.src_dir = self.project_root / 'src'
        self.data_dir = self.project_root / 'data'
        self.config_dir = self.config_path.parent
        
        # Dataset paths
        data_base_dir = self.get('data.base_dir', self.get('data.root', './data/hospital_data'))
        data_intersection_dir = self.get('data.intersection_dir', data_base_dir)
        embeddings_dir = self.get('data.embeddings_dir', './data/embeddings')
        output_dir = self.get('output.root', './output')
        model_cache_dir = self.get('text_encoder.model_cache_dir', './model_cache')
        
        self.dataset_dir = self._resolve_path(data_base_dir)
        self.intersection_dir = self._resolve_path(data_intersection_dir)
        self.output_dir = self._resolve_path(output_dir)
        self.model_cache_dir = self._resolve_path(model_cache_dir)
        
        # Embedding-cache directories
        self.embeddings_dir = self._resolve_path(embeddings_dir)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, path_value: str) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    def get(self, key: str, default=None) -> Any:
        """Get a nested configuration value"""
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    @property
    def random_state(self) -> int:
        """Random seed"""
        return int(self._config.get('random_state', self.get('project.random_seed', 2025)))

    @property
    def strategy_search_seed(self) -> int:
        """Strategy-search random seed"""
        return int(self.get('project.strategy_search_seed', self.random_state + 1))
    
    @property
    def n_splits(self) -> int:
        """Number of cross-validation folds"""
        return int(self._config.get('n_splits', self.get('evaluation.cv_folds', 5)))
    
    @property
    def label_col(self) -> str:
        """Label column name"""
        return self._config['features']['label_col']
    
    @property
    def text_col(self) -> str:
        """Text column name"""
        return self._config['features']['text_col']
    
    @property
    def common_features(self) -> List[str]:
        """Shared-feature list"""
        return self._config['features']['common_features']
    
    @property
    def exclude_cols(self) -> List[str]:
        """Columns excluded from numeric features"""
        return self._config['features']['exclude_cols']
    
    @property
    def hospitals(self) -> List[str]:
        """Hospital labels"""
        return list(self._config['hospitals'].keys())
    
    def get_hospital_config(self, hospital: str) -> Dict[str, Any]:
        """Get the configuration for one hospital"""
        return self._config['hospitals'][hospital]
    
    def get_hospital_data_path(self, hospital: str, data_type: str = 'full') -> Path:
        """
        Get a hospital data path
        
        Args:
            hospital: Hospital label
            data_type: 'full' or 'intersection'
        """
        hospital_config = self.get_hospital_config(hospital)
        if data_type == 'full':
            return self.dataset_dir / hospital_config['full_data']
        else:
            return self.intersection_dir / hospital_config['intersection_data']
    
    @property
    def text_encoders(self) -> Dict[str, Dict[str, Any]]:
        """Text-encoder configurations"""
        return self._config['text_encoders']
    
    def get_encoder_config(self, encoder_name: str) -> Dict[str, Any]:
        """Get a text-encoder configuration"""
        return self._config['text_encoders'][encoder_name]
    
    @property
    def local_model_type(self) -> str:
        """Local model type"""
        return self._config['models'].get('local_model', 'xgboost')
    
    @property
    def teacher_model_type(self) -> str:
        """Teacher model type"""
        return self._config['models'].get('teacher_model', 'xgboost')
    
    def get_model_params(self, model_type: str) -> Dict[str, Any]:
        """Get model hyperparameters"""
        return self._config.get('models', {}).get(model_type, {})
    
    @property
    def adaptive_pca_config(self) -> Dict[str, Any]:
        """Adaptive PCA configuration"""
        return self._config['adaptive']['pca']
    
    @property
    def adaptive_lambda_config(self) -> Dict[str, Any]:
        """Adaptive lambda configuration"""
        return self._config['adaptive']['lambda']
    
    @property
    def adaptive_domain_config(self) -> Dict[str, Any]:
        """Domain-adaptation configuration"""
        return self._config['adaptive']['domain_adaptation']
    
    @property
    def batch_test_config(self) -> Dict[str, Any]:
        """Batch-test configuration"""
        return self._config['batch_test']
    
    @property
    def evaluation_config(self) -> Dict[str, Any]:
        """Evaluation configuration"""
        return self._config['evaluation']
    
    @property
    def visualization_config(self) -> Dict[str, Any]:
        """Visualization configuration"""
        return self._config['visualization']
    
    def save(self, save_path: str = None):
        """Save the configuration to disk"""
        if save_path is None:
            save_path = self.config_path
        else:
            save_path = Path(save_path)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False)


# Global configuration instance
_global_config = None


def get_config(config_path: str = None) -> Config:
    """Get the global configuration instance"""
    global _global_config
    if _global_config is None or config_path is not None:
        _global_config = Config(config_path)
    return _global_config


def load_config(config_path: str = None) -> Config:
    """Load configuration (alias)"""
    return get_config(config_path)


