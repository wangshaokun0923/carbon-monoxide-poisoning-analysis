"""
Data loading utilities
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

from .config import get_config


class DataLoader:
    """Data loader"""
    
    def __init__(self, config=None):
        """
        Initialize data loader
        
        Args:
            config: Configuration object; defaults to the global config
        """
        self.config = config if config is not None else get_config()
    
    def load_full_data(self, hospital: str) -> Tuple[np.ndarray, np.ndarray, List[str], pd.Series]:
        """
        Load full feature data for one hospital
        
        Args:
            hospital: Hospital label
        
        Returns:
            X: Feature matrix
            y: Label vector
            feature_names: Feature-name list
            text_series: Text series
        """
        data_path = self.config.get_hospital_data_path(hospital, 'full')
        df = pd.read_csv(data_path)
        
        # Extract labels
        y = df[self.config.label_col].values
        
        # Extract text
        text_series = df[self.config.text_col]
        
        # Extract numeric features
        exclude_cols = set(self.config.exclude_cols)
        feature_cols = [c for c in df.columns 
                       if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
        
        X_df = df[feature_cols].copy()
        X_df = X_df.apply(pd.to_numeric, errors='coerce')
        X = X_df.values
        
        return X, y, feature_cols, text_series
    
    def load_intersection_data(self, hospital: str) -> Tuple[np.ndarray, np.ndarray, pd.Series]:
        """
        Load shared-feature data for one hospital
        
        Args:
            hospital: Hospital label
        
        Returns:
            X: Feature matrix
            y: Label vector
            text_series: Text series
        """
        data_path = self.config.get_hospital_data_path(hospital, 'intersection')
        df = pd.read_csv(data_path)
        
        # Extract labels
        y = df[self.config.label_col].values
        
        # Extract text
        text_series = df[self.config.text_col]
        
        # Extract shared features
        common_features = self.config.common_features
        valid_cols = []
        for col in common_features:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                valid_cols.append(col)
        
        X_df = df[valid_cols].copy()
        X = X_df.values
        
        return X, y, text_series
    
    def load_hospital_data(self, hospital: str, teacher_hospitals: List[str] = None) -> dict:
        """
        Load Local and Teacher data for one target hospital
        
        Args:
            hospital: Target hospital
            teacher_hospitals: Teacher hospital labels; defaults to all non-target hospitals
        
        Returns:
            data_dict: Dictionary containing all loaded arrays and metadata
        """
        # Load Local data with the full target-site feature space
        X_local_full, y_local, feature_names_local, text_local = self.load_full_data(hospital)
        
        # Load Local shared-feature data for Teacher-space prediction
        X_local_common, _, text_local_common = self.load_intersection_data(hospital)
        
        # Select Teacher hospitals
        if teacher_hospitals is None:
            all_hospitals = self.config.hospitals
            teacher_hospitals = [h for h in all_hospitals if h != hospital]
        
        # Load Teacher data
        X_teachers, y_teachers, texts_teachers = [], [], []
        teacher_texts_by_hospital: Dict[str, pd.Series] = {}
        teacher_samples = []
        
        for teacher_hosp in teacher_hospitals:
            X_t, y_t, text_t = self.load_intersection_data(teacher_hosp)
            X_teachers.append(X_t)
            y_teachers.append(y_t)
            texts_teachers.append(text_t)
            teacher_texts_by_hospital[teacher_hosp] = text_t.reset_index(drop=True)
            teacher_samples.append(len(y_t))
        
        # Pool Teacher data
        X_teacher = np.vstack(X_teachers)
        y_teacher = np.concatenate(y_teachers)
        text_teacher = pd.concat(texts_teachers, ignore_index=True)
        
        return {
            'hospital': hospital,
            'teacher_hospitals': teacher_hospitals,
            'teacher_samples': teacher_samples,
            
            # Local data
            'X_local_full': X_local_full,
            'X_local_common': X_local_common,
            'y_local': y_local,
            'text_local': text_local,
            'feature_names_local': feature_names_local,
            
            # Teacher data
            'X_teacher': X_teacher,
            'y_teacher': y_teacher,
            'text_teacher': text_teacher,
            'teacher_texts_by_hospital': teacher_texts_by_hospital,
            
            # Data metadata
            'n_local': len(y_local),
            'n_teacher': len(y_teacher),
            'n_features_local': X_local_full.shape[1],
            'n_features_common': X_local_common.shape[1],
            'pos_rate_local': y_local.mean(),
            'pos_rate_teacher': y_teacher.mean()
        }
    
    def get_data_summary(self, hospital: str = None) -> pd.DataFrame:
        """
        Build a data-summary table
        
        Args:
            hospital: Hospital label; use None for all hospitals
        
        Returns:
            summary_df: Data-summary DataFrame
        """
        hospitals = [hospital] if hospital else self.config.hospitals
        
        summary_data = []
        for hosp in hospitals:
            data = self.load_hospital_data(hosp)
            summary_data.append({
                'hospital': hosp,
                'n_samples': data['n_local'],
                'n_features_full': data['n_features_local'],
                'n_features_common': data['n_features_common'],
                'pos_rate': f"{data['pos_rate_local']:.2%}",
                'n_positive': int(data['y_local'].sum()),
                'n_negative': int(len(data['y_local']) - data['y_local'].sum())
            })
        
        return pd.DataFrame(summary_data)


