"""Minimal smoke test for the public M_prior package.

This script does not run the full cross-hospital training pipeline. It only
imports the package and exercises the parts that do not require real data
(``AdaptivePCA``, ``DomainAdaptation``, ``AdaptiveFusion`` and the calibration
helpers) on synthetic arrays. Use it to verify the public release installs
cleanly.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mprior.adaptive_fusion import AdaptiveFusion, grid_search_lambda
from mprior.adaptive_pca import AdaptivePCA
from mprior.calibration import apply_calibration, evaluate_calibration
from mprior.domain_adaptation import DomainAdaptation, compute_domain_shift


def main() -> None:
    rng = np.random.default_rng(2025)
    n_samples = 200
    n_features = 16

    X_source = rng.normal(size=(n_samples, n_features)) * 1.5 + 0.4
    X_target = rng.normal(size=(n_samples, n_features))

    pca = AdaptivePCA()
    transformed = pca.fit_transform(X_source, n_components=8)
    assert transformed.shape == (n_samples, 8)

    shift = compute_domain_shift(X_source, X_target)
    da = DomainAdaptation()
    _, weights = da.apply(X_source, X_target, method="instance_weight")
    assert weights is not None and weights.shape[0] == n_samples

    p_local = rng.beta(2.0, 5.0, size=n_samples)
    p_teacher = rng.beta(3.0, 4.0, size=n_samples)
    y_true = (rng.uniform(size=n_samples) < 0.2).astype(int)

    fusion = AdaptiveFusion()
    fusion.compute_adaptive_lambda(X_source, X_target)
    p_fused = fusion.fuse_predictions(p_local, p_teacher)
    grid = grid_search_lambda(p_local, p_teacher, y_true, np.linspace(0.0, 0.5, 6))

    calibrated = apply_calibration(y_true, p_local, p_local, method="platt")
    calibration_metrics = evaluate_calibration(y_true, calibrated)

    print({
        "shift_score": round(shift, 4),
        "best_lambda": grid["best_lambda"],
        "fused_mean": round(float(np.mean(p_fused)), 4),
        "calibration_brier": round(calibration_metrics["brier_score"], 4),
    })


if __name__ == "__main__":
    main()
