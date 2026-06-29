"""
Unified cross-hospital prediction framework
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, roc_curve
from sklearn.metrics import recall_score, f1_score, matthews_corrcoef, brier_score_loss
from sklearn.svm import SVC
from xgboost import XGBClassifier
from typing import Dict, Any, Tuple, Union, List
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
import warnings
warnings.filterwarnings('ignore')

from .config import get_config
from .data_loader import DataLoader
from .text_encoder import TransformerTextEncoder
from .adaptive_pca import AdaptivePCA
from .domain_adaptation import DomainAdaptation
from .adaptive_fusion import AdaptiveFusion
from .calibration import apply_calibration


class UnifiedCrossHospitalFramework:
    """Unified cross-hospital prediction framework"""
    
    def __init__(self, config_path: str = None):
        self.config = get_config(config_path)
        self.data_loader = DataLoader(self.config)
        self.local_model_type = self.config.local_model_type
        self.teacher_model_type = self.config.teacher_model_type
        self.text_encoder = None
        self.adaptive_fusion = AdaptiveFusion(self.config)
        self.encoder_name = None
        self.pca_dim = None
        self.lambda_value = None
        self.da_method = None
        self.calibration_method = None
        self.data = None
        self._emb_local = None
        self._emb_teacher = None
        self._last_cv_result = None

    def load_data(self, hospital: str, teacher_hospitals: list = None):
        self.data = self.data_loader.load_hospital_data(hospital, teacher_hospitals)
        self._emb_local = None
        self._emb_teacher = None
        self._last_cv_result = None
        return self
    
    def _get_xgboost_model(self, pos_rate: float) -> XGBClassifier:
        params = self.config.get_model_params('xgboost')
        scale_pos_weight = (1 - pos_rate) / (pos_rate + 1e-6)
        return XGBClassifier(
            n_estimators=params.get('n_estimators', 100),
            max_depth=params.get('max_depth', 3),
            learning_rate=params.get('learning_rate', 0.1),
            subsample=params.get('subsample', 0.8),
            scale_pos_weight=scale_pos_weight,
            random_state=self.config.random_state,
            use_label_encoder=False,
            eval_metric='logloss'
        )

    def _get_svm_model(self) -> SVC:
        params = self.config.get_model_params('svm')
        return SVC(
            C=params.get('C', 1.0),
            kernel=params.get('kernel', 'rbf'),
            gamma=params.get('gamma', 'scale'),
            probability=True,
            class_weight='balanced',
            random_state=self.config.random_state
        )

    def _get_model(self, model_type: str, pos_rate: float):
        if model_type == 'xgboost':
            return self._get_xgboost_model(pos_rate)
        elif model_type == 'svm':
            return self._get_svm_model()
        else:
            raise ValueError(f"Unknown model type '{model_type}'. Supported: 'xgboost', 'svm'.")

    def _default_encoder_name(self) -> str:
        return self.config.get('release_prediction.default_encoder', 'bge_base')

    def _default_pca_dim(self) -> int:
        return int(self.config.get('release_prediction.pca_dim', 64))

    def _default_lambda_grid(self) -> List[float]:
        lambda_grid = self.config.get('release_prediction.lambda_grid', [0.0, 0.1, 0.2, 0.3, 0.5])
        return [float(value) for value in lambda_grid]

    def _default_da_methods(self) -> List[str]:
        return list(self.config.get('release_prediction.domain_adaptations', ['none', 'instance_weight']))

    def _default_calibrations(self) -> List[str]:
        return list(self.config.get('release_prediction.calibrations', ['none', 'platt', 'isotonic']))

    def _ensure_embeddings(self, encoder_name: str = None):
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        encoder_name = encoder_name or self.encoder_name or self._default_encoder_name()
        if self.text_encoder is None or self.encoder_name != encoder_name:
            self.text_encoder = TransformerTextEncoder(encoder_name, self.config)
            self.encoder_name = encoder_name
            self._emb_local = None
            self._emb_teacher = None

        if self._emb_local is None:
            self._emb_local = self.text_encoder.get_embeddings(self.data['hospital'], self.data['text_local'])

        if self._emb_teacher is None:
            teacher_embeddings = []
            for teacher_hosp in self.data['teacher_hospitals']:
                teacher_text = self.data['teacher_texts_by_hospital'][teacher_hosp]
                teacher_embeddings.append(self.text_encoder.get_embeddings(teacher_hosp, teacher_text))
            self._emb_teacher = np.vstack(teacher_embeddings)

    def _fit_fill_values(self, X: np.ndarray) -> np.ndarray:
        fill_values = np.nanmedian(X, axis=0)
        fill_values = np.where(np.isnan(fill_values), 0.0, fill_values)
        return fill_values

    def _apply_fill_values(self, X: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.where(np.isnan(X), fill_values, X)

    def _calculate_youden_threshold(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        idx = int(np.argmax(tpr - fpr))
        threshold = float(thresholds[idx])
        if not np.isfinite(threshold):
            return 0.5
        return threshold

    def _calculate_calibration_terms(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[float, float, float]:
        y_pred_proba = np.clip(y_pred_proba, 1e-6, 1 - 1e-6)
        logit_pred = np.log(y_pred_proba / (1 - y_pred_proba))

        intercept = np.nan
        slope = np.nan
        try:
            X = sm.add_constant(logit_pred)
            fitted = sm.Logit(y_true, X).fit(disp=False)
            intercept = float(fitted.params[0])
            slope = float(fitted.params[1])
        except Exception:
            pass

        try:
            frac = min(0.75, max(0.2, 200 / max(len(y_true), 1)))
            smoothed = lowess(y_true, y_pred_proba, frac=frac, return_sorted=False)
            ici = float(np.mean(np.abs(smoothed - y_pred_proba)))
        except Exception:
            ici = np.nan

        return intercept, slope, ici

    def _bootstrap_ci(self, y_true: np.ndarray, y_pred_proba: np.ndarray, scorer, n_resamples: int) -> Tuple[float, float]:
        rng = np.random.RandomState(self.config.random_state)
        scores = []
        n_samples = len(y_true)
        for _ in range(n_resamples):
            sample_idx = rng.randint(0, n_samples, n_samples)
            y_sample = y_true[sample_idx]
            if len(np.unique(y_sample)) < 2:
                continue
            scores.append(scorer(y_sample, y_pred_proba[sample_idx]))
        if not scores:
            return np.nan, np.nan
        ci_lower, ci_upper = np.percentile(scores, [2.5, 97.5])
        return float(ci_lower), float(ci_upper)

    def _run_strategy_cv(self, da_method: str, calibration: str,
                         lambda_grid: List[float], n_splits: int = None) -> Dict[str, Any]:
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        self._ensure_embeddings(self.encoder_name)
        n_splits = n_splits or self.config.n_splits

        y_local = self.data['y_local']
        lambda_grid = [float(value) for value in lambda_grid]
        predictions_by_lambda = {lam: np.zeros(len(y_local), dtype=float) for lam in lambda_grid}
        local_predictions = np.zeros(len(y_local), dtype=float)
        teacher_predictions = np.zeros(len(y_local), dtype=float)
        fold_index = np.full(len(y_local), -1, dtype=int)
        fold_summaries = []
        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.config.strategy_search_seed
        )

        for fold_id, (train_idx, test_idx) in enumerate(skf.split(self.data['X_local_full'], y_local)):
            y_train = y_local[train_idx]
            X_local_full_train = self.data['X_local_full'][train_idx]
            X_local_full_test = self.data['X_local_full'][test_idx]
            X_local_common_train = self.data['X_local_common'][train_idx]
            X_local_common_test = self.data['X_local_common'][test_idx]
            emb_local_train = self._emb_local[train_idx]
            emb_local_test = self._emb_local[test_idx]

            adaptive_pca = AdaptivePCA(self.config)
            adaptive_pca.fit(
                np.vstack([self._emb_teacher, emb_local_train]),
                n_components=self.pca_dim
            )
            emb_teacher_pca = adaptive_pca.transform(self._emb_teacher)
            emb_local_train_pca = adaptive_pca.transform(emb_local_train)
            emb_local_test_pca = adaptive_pca.transform(emb_local_test)

            X_teacher_all = np.hstack([self.data['X_teacher'], emb_teacher_pca])
            X_local_train_full_text = np.hstack([X_local_full_train, emb_local_train_pca])
            X_local_test_full_text = np.hstack([X_local_full_test, emb_local_test_pca])
            X_local_train_common_text = np.hstack([X_local_common_train, emb_local_train_pca])
            X_local_test_common_text = np.hstack([X_local_common_test, emb_local_test_pca])

            teacher_fill = self._fit_fill_values(X_teacher_all)
            full_fill = self._fit_fill_values(X_local_train_full_text)
            common_fill = self._fit_fill_values(X_local_train_common_text)

            X_teacher_all = self._apply_fill_values(X_teacher_all, teacher_fill)
            X_local_train_full_text = self._apply_fill_values(X_local_train_full_text, full_fill)
            X_local_test_full_text = self._apply_fill_values(X_local_test_full_text, full_fill)
            X_local_train_common_text = self._apply_fill_values(X_local_train_common_text, common_fill)
            X_local_test_common_text = self._apply_fill_values(X_local_test_common_text, common_fill)

            domain_adaptation = DomainAdaptation(self.config)
            X_teacher_adapted, sample_weights = domain_adaptation.apply(
                X_teacher_all,
                X_local_train_common_text,
                method=da_method
            )

            teacher_scaler = StandardScaler()
            X_teacher_scaled = teacher_scaler.fit_transform(X_teacher_adapted)
            teacher_model = self._get_model(self.teacher_model_type, self.data['y_teacher'].mean())
            if sample_weights is not None and self.teacher_model_type == 'xgboost':
                teacher_model.fit(X_teacher_scaled, self.data['y_teacher'], sample_weight=sample_weights)
            else:
                teacher_model.fit(X_teacher_scaled, self.data['y_teacher'])

            local_scaler = StandardScaler()
            X_local_train_scaled = local_scaler.fit_transform(X_local_train_full_text)
            local_model = self._get_model(self.local_model_type, y_train.mean())
            local_model.fit(X_local_train_scaled, y_train)

            X_local_test_scaled = local_scaler.transform(X_local_test_full_text)
            X_local_train_common_scaled = teacher_scaler.transform(X_local_train_common_text)
            X_local_test_common_scaled = teacher_scaler.transform(X_local_test_common_text)

            p_local_train = local_model.predict_proba(X_local_train_scaled)[:, 1]
            p_local_test = local_model.predict_proba(X_local_test_scaled)[:, 1]
            p_teacher_train = teacher_model.predict_proba(X_local_train_common_scaled)[:, 1]
            p_teacher_test = teacher_model.predict_proba(X_local_test_common_scaled)[:, 1]

            local_predictions[test_idx] = p_local_test
            teacher_predictions[test_idx] = p_teacher_test
            fold_index[test_idx] = fold_id

            for lam in lambda_grid:
                p_train_fused = self.adaptive_fusion.fuse_predictions(p_local_train, p_teacher_train, lam)
                p_test_fused = self.adaptive_fusion.fuse_predictions(p_local_test, p_teacher_test, lam)
                if calibration != 'none':
                    p_test_fused = apply_calibration(y_train, p_train_fused, p_test_fused, calibration)
                predictions_by_lambda[lam][test_idx] = p_test_fused

            fold_summaries.append({
                'fold': fold_id,
                'pca_dim': adaptive_pca.selected_dim,
                'da_method': domain_adaptation.method,
                'domain_shift': getattr(domain_adaptation, 'shift_score', np.nan)
            })

        lambda_metrics = []
        best_lambda = lambda_grid[0]
        best_auc = -np.inf
        for lam in lambda_grid:
            lam_auc = roc_auc_score(y_local, predictions_by_lambda[lam])
            lambda_metrics.append({
                'domain_adaptation': da_method,
                'calibration': calibration,
                'lambda': lam,
                'auc': float(lam_auc)
            })
            if lam_auc > best_auc:
                best_auc = lam_auc
                best_lambda = lam

        return {
            'best_lambda': float(best_lambda),
            'best_auc': float(best_auc),
            'best_predictions': predictions_by_lambda[best_lambda],
            'local_predictions': local_predictions,
            'teacher_predictions': teacher_predictions,
            'fold_index': fold_index,
            'lambda_metrics': lambda_metrics,
            'fold_summaries': fold_summaries,
            'selected_pca_dim': int(pd.Series([item['pca_dim'] for item in fold_summaries]).mode().iat[0])
        }
    
    def fit(self, encoder_name: str = 'bge_base', pca_dim: int = None,
           lambda_value: float = None, da_method: str = None,
           calibration: str = 'none', random_seed: int = None,
           local_model: str = None, teacher_model: str = None):
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        if random_seed is not None:
            self.config._config['random_state'] = random_seed

        self.encoder_name = encoder_name or self._default_encoder_name()
        self.pca_dim = int(pca_dim if pca_dim is not None else self._default_pca_dim())
        self.lambda_value = float(lambda_value) if lambda_value is not None else None
        self.da_method = da_method or 'none'
        self.calibration_method = calibration
        if local_model is not None:
            self.local_model_type = local_model
        if teacher_model is not None:
            self.teacher_model_type = teacher_model
        self._ensure_embeddings(self.encoder_name)
        self._last_cv_result = None
        return self
    
    def predict_proba_cv(self, n_splits: int = 5, return_fold_data: bool = False) -> Union[np.ndarray, Tuple]:
        if self.data is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")

        if self.encoder_name is None:
            self.fit(
                encoder_name=self._default_encoder_name(),
                pca_dim=self._default_pca_dim(),
                lambda_value=self.lambda_value,
                da_method=self.da_method,
                calibration=self.calibration_method or 'none'
            )

        lambda_grid = [self.lambda_value] if self.lambda_value is not None else self._default_lambda_grid()
        result = self._run_strategy_cv(
            da_method=self.da_method or 'none',
            calibration=self.calibration_method or 'none',
            lambda_grid=lambda_grid,
            n_splits=n_splits
        )
        self.lambda_value = result['best_lambda']
        self.pca_dim = result['selected_pca_dim']
        self._last_cv_result = result

        if return_fold_data:
            return result['best_predictions'], result['fold_summaries']
        return result['best_predictions']
    
    def evaluate(self, n_splits: int = 5) -> Dict[str, float]:
        y_pred_proba = self.predict_proba_cv(n_splits=n_splits)
        y_true = self.data['y_local']
        return self._calculate_metrics(y_true, y_pred_proba)
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        threshold = self._calculate_youden_threshold(y_true, y_pred_proba)
        y_pred = (y_pred_proba >= threshold).astype(int)
        metrics = {
            'auc': float(roc_auc_score(y_true, y_pred_proba)),
            'auprc': float(average_precision_score(y_true, y_pred_proba)),
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'sensitivity': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, zero_division=0)),
            'mcc': float(matthews_corrcoef(y_true, y_pred)),
            'brier': float(brier_score_loss(y_true, y_pred_proba)),
            'youden_threshold': float(threshold),
            'prevalence': float(np.mean(y_true))
        }

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        metrics['ppv'] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        metrics['npv'] = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

        cal_intercept, cal_slope, ici = self._calculate_calibration_terms(y_true, y_pred_proba)
        metrics['calibration_intercept'] = float(cal_intercept) if np.isfinite(cal_intercept) else np.nan
        metrics['calibration_slope'] = float(cal_slope) if np.isfinite(cal_slope) else np.nan
        metrics['ici'] = float(ici) if np.isfinite(ici) else np.nan
        prevalence = metrics['prevalence']
        metrics['bss'] = float(1 - metrics['brier'] / (prevalence * (1 - prevalence) + 1e-12))

        return metrics

    def _build_bootstrap_summary(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        n_resamples = int(self.config.get('evaluation.bootstrap_resamples', 1000))
        auc_ci = self._bootstrap_ci(y_true, y_pred_proba, roc_auc_score, n_resamples)
        auprc_ci = self._bootstrap_ci(y_true, y_pred_proba, average_precision_score, n_resamples)
        brier_ci = self._bootstrap_ci(y_true, y_pred_proba, brier_score_loss, n_resamples)
        return {
            'auc_ci_lower': auc_ci[0],
            'auc_ci_upper': auc_ci[1],
            'auprc_ci_lower': auprc_ci[0],
            'auprc_ci_upper': auprc_ci[1],
            'brier_ci_lower': brier_ci[0],
            'brier_ci_upper': brier_ci[1]
        }

    def run(self, target_hospital: str, output_dir=None) -> Dict[str, Any]:
        self.load_data(target_hospital)
        self.fit(
            encoder_name=self._default_encoder_name(),
            pca_dim=self._default_pca_dim(),
            calibration='none',
            random_seed=self.config.random_state
        )

        best_result = None
        best_da_method = None
        best_calibration = None
        strategy_rows = []

        for da_method in self._default_da_methods():
            for calibration in self._default_calibrations():
                strategy_result = self._run_strategy_cv(
                    da_method=da_method,
                    calibration=calibration,
                    lambda_grid=self._default_lambda_grid(),
                    n_splits=self.config.n_splits
                )
                strategy_rows.extend(strategy_result['lambda_metrics'])
                if best_result is None or strategy_result['best_auc'] > best_result['best_auc']:
                    best_result = strategy_result
                    best_da_method = da_method
                    best_calibration = calibration

        self.da_method = best_da_method
        self.calibration_method = best_calibration
        self.lambda_value = best_result['best_lambda']
        self.pca_dim = best_result['selected_pca_dim']
        self._last_cv_result = best_result

        y_true = self.data['y_local']
        metrics = self._calculate_metrics(y_true, best_result['best_predictions'])
        metrics.update(self._build_bootstrap_summary(y_true, best_result['best_predictions']))

        predictions = pd.DataFrame({
            'fold': best_result['fold_index'],
            'y_true': y_true,
            'y_pred_proba': best_result['best_predictions'],
            'p_local': best_result['local_predictions'],
            'p_teacher': best_result['teacher_predictions']
        })

        return {
            'metrics': metrics,
            'predictions': predictions,
            'best_config': {
                'domain_adaptation': best_da_method,
                'calibration': best_calibration,
                'lambda': best_result['best_lambda'],
                'encoder': self.encoder_name,
                'pca_dim': best_result['selected_pca_dim'],
                'seed': self.config.strategy_search_seed
            },
            'search_results': pd.DataFrame(strategy_rows),
            'fold_summaries': pd.DataFrame(best_result['fold_summaries'])
        }
    
    def get_adaptive_params(self) -> Dict[str, Any]:
        return {
            'hospital': self.data['hospital'] if self.data else None,
            'teacher_hospitals': self.data['teacher_hospitals'] if self.data else None,
            'encoder_name': self.encoder_name,
            'pca_dim': self.pca_dim,
            'lambda_value': self.lambda_value,
            'da_method': self.da_method,
            'calibration_method': self.calibration_method,
            'local_model': self.local_model_type,
            'teacher_model': self.teacher_model_type
        }
    
    def get_summary(self) -> Dict[str, Any]:
        summary = {
            'adaptive_params': self.get_adaptive_params(),
            'data_info': {
                'n_local': self.data['n_local'] if self.data else 0,
                'n_teacher': self.data['n_teacher'] if self.data else 0,
                'pos_rate_local': self.data['pos_rate_local'] if self.data else 0,
                'pos_rate_teacher': self.data['pos_rate_teacher'] if self.data else 0
            }
        }

        if self._last_cv_result is not None:
            summary['last_cv'] = {
                'best_lambda': self._last_cv_result['best_lambda'],
                'best_auc': self._last_cv_result['best_auc'],
                'selected_pca_dim': self._last_cv_result['selected_pca_dim']
            }
        summary['adaptive_fusion'] = self.adaptive_fusion.get_stats()
        return summary


