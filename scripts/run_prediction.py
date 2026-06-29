"""End-to-end entry point for the M_prior prediction pipeline.

Runs cross-validation on a single target hospital, performs strategy grid
search (domain adaptation x calibration), selects the best configuration by
cross-validated AUROC, and writes metrics, predictions, plot-data snapshots
and publication figures to the output directory.

Usage
-----
    python scripts/run_prediction.py \
        --config configs/default.yaml \
        --hospital A \
        --output output/hospital_A

The configuration file is parsed once and passed to the framework. No paths
are hard-coded in this script.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mprior import UnifiedCrossHospitalFramework  # noqa: E402


HOSPITAL_LABELS = {
    "A": "Hospital A",
    "B": "Hospital B",
    "C": "Hospital C",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run M_prior cross-hospital DNS prediction on one target hospital.",
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config.")
    parser.add_argument("--hospital", required=True, choices=["A", "B", "C"], help="Target hospital.")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for this hospital.")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO).")
    return parser.parse_args()


def setup_logging(output_dir: Path, level: str) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("m_prior")
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(log_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.8,
        "grid.color": "#D0D0D0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def build_plot_data(y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, pd.DataFrame]:
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
    frac_pos, mean_pred = calibration_curve(y_true, y_pred_proba, n_bins=10, strategy="quantile")
    prevalence = float(np.mean(y_true))

    thresholds = np.arange(0.01, 0.51, 0.01)
    net_benefits_model = []
    net_benefits_all = []
    for thresh in thresholds:
        y_pred_binary = (y_pred_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
        n_samples = len(y_true)
        net_benefits_model.append((tp / n_samples) - (fp / n_samples) * (thresh / (1 - thresh)))
        net_benefits_all.append(prevalence - (1 - prevalence) * (thresh / (1 - thresh)))

    return {
        "roc": pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr,
            "threshold": roc_thresholds,
        }),
        "pr": pd.DataFrame({
            "recall": recall,
            "precision": precision,
            "threshold": np.append(pr_thresholds, np.nan),
        }),
        "calibration": pd.DataFrame({
            "mean_predicted_value": mean_pred,
            "fraction_of_positives": frac_pos,
        }),
        "dca": pd.DataFrame({
            "threshold": thresholds,
            "net_benefit_model": net_benefits_model,
            "net_benefit_all": net_benefits_all,
            "net_benefit_none": np.zeros_like(thresholds),
        })
    }


def save_plot_data(plot_data: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    plot_data_dir = output_dir / "plot_data"
    plot_data_dir.mkdir(parents=True, exist_ok=True)
    plot_data["roc"].to_csv(plot_data_dir / "roc_data.csv", index=False, encoding="utf-8-sig")
    plot_data["pr"].to_csv(plot_data_dir / "pr_data.csv", index=False, encoding="utf-8-sig")
    plot_data["calibration"].to_csv(plot_data_dir / "calibration_data.csv", index=False, encoding="utf-8-sig")
    plot_data["dca"].to_csv(plot_data_dir / "dca_data.csv", index=False, encoding="utf-8-sig")


def save_figures(plot_data: Dict[str, pd.DataFrame], y_true: np.ndarray,
                 y_pred_proba: np.ndarray, hospital_label: str, output_dir: Path) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(plot_data["roc"]["fpr"], plot_data["roc"]["tpr"], color="#2D5680", linewidth=2)
    ax.plot([0, 1], [0, 1], color="#7F7F7F", linestyle="--", linewidth=1.5)
    ax.set_xlabel("False positive rate", fontsize=24)
    ax.set_ylabel("True positive rate", fontsize=24)
    ax.set_title(f"ROC curve - {hospital_label}", fontsize=28, fontweight="bold")
    ax.tick_params(labelsize=20)
    ax.legend([f"AUC = {auc(plot_data['roc']['fpr'], plot_data['roc']['tpr']):.3f}", "Random"], fontsize=20)
    for fmt in ("png", "pdf"):
        fig.savefig(figures_dir / f"roc_curve.{fmt}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot([0, 1], [0, 1], color="#7F7F7F", linestyle="--", linewidth=1.5)
    ax.plot(
        plot_data["calibration"]["mean_predicted_value"],
        plot_data["calibration"]["fraction_of_positives"],
        color="#D77367",
        linewidth=2,
        marker="o"
    )
    ax.set_xlabel("Mean predicted probability", fontsize=24)
    ax.set_ylabel("Observed event rate", fontsize=24)
    ax.set_title(f"Calibration curve - {hospital_label}", fontsize=28, fontweight="bold")
    ax.tick_params(labelsize=20)
    ax.legend(["Perfect calibration", f"Brier = {brier_score_loss(y_true, y_pred_proba):.3f}"], fontsize=20)
    for fmt in ("png", "pdf"):
        fig.savefig(figures_dir / f"calibration.{fmt}")
    plt.close(fig)

    prevalence = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(plot_data["pr"]["recall"], plot_data["pr"]["precision"], color="#EC9453", linewidth=2)
    ax.plot([0, 1], [prevalence, prevalence], color="#7F7F7F", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Recall", fontsize=24)
    ax.set_ylabel("Precision", fontsize=24)
    ax.set_title(f"Precision-recall curve - {hospital_label}", fontsize=28, fontweight="bold")
    ax.tick_params(labelsize=20)
    ax.legend([f"AP = {average_precision_score(y_true, y_pred_proba):.3f}", f"Prevalence = {prevalence:.3f}"], fontsize=20)
    for fmt in ("png", "pdf"):
        fig.savefig(figures_dir / f"pr_curve.{fmt}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(plot_data["dca"]["threshold"], plot_data["dca"]["net_benefit_model"], color="#2D5680", linewidth=2)
    ax.plot(plot_data["dca"]["threshold"], plot_data["dca"]["net_benefit_all"], color="#7F7F7F", linestyle="--", linewidth=1.5)
    ax.plot(plot_data["dca"]["threshold"], plot_data["dca"]["net_benefit_none"], color="#000000", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Threshold probability", fontsize=24)
    ax.set_ylabel("Net benefit", fontsize=24)
    ax.set_title(f"Decision curve analysis - {hospital_label}", fontsize=28, fontweight="bold")
    ax.tick_params(labelsize=20)
    ax.legend(["Model", "Treat all", "Treat none"], fontsize=20)
    for fmt in ("png", "pdf"):
        fig.savefig(figures_dir / f"dca.{fmt}")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    logger = setup_logging(args.output, args.log_level)
    configure_style()

    logger.info("Starting M_prior prediction pipeline")
    logger.info("Target hospital: %s", args.hospital)
    logger.info("Output directory: %s", args.output)

    framework = UnifiedCrossHospitalFramework(config_path=str(args.config))
    hospital_label = HOSPITAL_LABELS[args.hospital]
    results = framework.run(target_hospital=args.hospital, output_dir=args.output)

    metrics_payload = {
        "hospital": args.hospital,
        **results["metrics"],
        "best_da_method": results["best_config"]["domain_adaptation"],
        "best_calibration": results["best_config"]["calibration"],
        "lambda": results["best_config"]["lambda"],
        "encoder": results["best_config"]["encoder"],
        "pca_dim": results["best_config"]["pca_dim"],
        "seed": results["best_config"]["seed"],
        "fold_internal_pca": True,
    }

    metrics_path = args.output / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
    logger.info("Wrote metrics to %s", metrics_path)

    predictions_path = args.output / "predictions.csv"
    results["predictions"].to_csv(predictions_path, index=False, encoding="utf-8-sig")
    logger.info("Wrote predictions to %s", predictions_path)

    search_results_path = args.output / "search_results.csv"
    results["search_results"].to_csv(search_results_path, index=False, encoding="utf-8-sig")
    logger.info("Wrote search results to %s", search_results_path)

    fold_summary_path = args.output / "fold_summaries.csv"
    results["fold_summaries"].to_csv(fold_summary_path, index=False, encoding="utf-8-sig")
    logger.info("Wrote fold summaries to %s", fold_summary_path)

    y_true = results["predictions"]["y_true"].to_numpy()
    y_pred_proba = results["predictions"]["y_pred_proba"].to_numpy()
    plot_data = build_plot_data(y_true, y_pred_proba)
    save_plot_data(plot_data, args.output)
    save_figures(plot_data, y_true, y_pred_proba, hospital_label, args.output)
    logger.info("Saved plot-data snapshots and publication figures")

    logger.info("Best configuration: DA=%s, Cal=%s, lambda=%.2f",
                results["best_config"]["domain_adaptation"],
                results["best_config"]["calibration"],
                results["best_config"]["lambda"])
    logger.info("Cross-validated AUROC: %.4f", results["metrics"]["auc"])
    logger.info("Done.")


if __name__ == "__main__":
    main()
