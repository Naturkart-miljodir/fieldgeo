from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_predict, cross_validate

from fjelz.mappings import DEFAULT_CLASS_MAPPING


def plot_feature_importance(
    model,
    feature_names: list[str],
    outdir: Path | None = None,
    filename: str = "feature_importance.png",
) -> np.ndarray:
    """
    Plot and save feature importance from a fitted model.

    Args:
        model: Fitted sklearn pipeline or estimator with feature_importances_
        feature_names: List of feature names
        outdir: Output directory path. If None, saves to current directory
        filename: Output filename

    Returns:
        Array of feature importances sorted in descending order
    """
    logger.info("Computing feature importance")

    # Extract the final estimator from pipeline if needed
    if hasattr(model, "steps"):
        final_estimator = model.steps[-1][1]
    else:
        final_estimator = model

    importances = final_estimator.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    sorted_importances = importances[sorted_idx]
    sorted_feature_names = np.array(feature_names)[sorted_idx]

    # Create figure
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(sorted_importances)), sorted_importances)
    plt.xticks(
        range(len(sorted_importances)),
        sorted_feature_names,
        rotation=45,
        ha="right",
    )
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Feature Importance")
    plt.tight_layout()

    # Save figure
    outpath = Path(outdir) / filename if outdir else Path(filename)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Feature importance plot saved to {outpath}")

    return sorted_importances


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_mapping: dict,
    outdir: Path | None = None,
    filename: str = "confusion_matrix.png",
    normalize: str | None = None,
) -> np.ndarray:
    """
    Plot and save confusion matrix, and print it to terminal.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_mapping: Dictionary mapping class IDs to class names
        outdir: Output directory path. If None, saves to current directory
        filename: Output filename
        normalize: Normalization mode for confusion matrix ('true', 'pred', 'all', or None)

    Returns:
        Confusion matrix array
    """
    logger.info("Computing confusion matrix")

    labels = list(class_mapping.keys())
    display_labels = list(class_mapping.values())

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)

    # Print confusion matrix to terminal
    cm_df = pd.DataFrame(cm, index=display_labels, columns=display_labels)
    logger.info(f"\nConfusion Matrix:\n{cm_df}")

    # Create display
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    fig, ax = plt.subplots(figsize=(12, 10))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues")
    plt.tight_layout()

    # Save figure
    outpath = Path(outdir) / filename if outdir else Path(filename)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Confusion matrix plot saved to {outpath}")

    return cm


def save_confusion_matrix_csv(
    cm: np.ndarray,
    class_mapping: dict,
    outdir: Path | None = None,
    filename: str = "confusion_matrix.csv",
) -> None:
    """
    Save confusion matrix to CSV file.

    Args:
        cm: Confusion matrix array
        class_mapping: Dictionary mapping class IDs to class names
        outdir: Output directory path. If None, saves to current directory
        filename: Output filename
    """
    class_names = list(class_mapping.values())
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    outpath = Path(outdir) / filename if outdir else Path(filename)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    cm_df.to_csv(outpath)

    logger.info(f"Confusion matrix CSV saved to {outpath}")


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_mapping: dict,
    outdir: Path | None = None,
    filename: str = "classification_report.txt",
) -> str:
    """
    Generate and save classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_mapping: Dictionary mapping class IDs to class names
        outdir: Output directory path. If None, saves to current directory
        filename: Output filename

    Returns:
        Classification report as string
    """
    logger.info("Generating classification report")

    labels = list(class_mapping.keys())
    target_names = list(class_mapping.values())

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=target_names
    )

    # Print to console
    print(report)

    # Save to file
    if outdir is not None or filename:
        outpath = Path(outdir) / filename if outdir else Path(filename)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        with open(outpath, "w") as f:
            f.write(report)
        logger.info(f"Classification report saved to {outpath}")

    return report


def evaluate_cv_performance(
    cv_results_dict: dict,
    split_id: np.ndarray,
    class_mapping: dict = None,
    outdir: Path | None = None,
) -> dict:
    """
    Evaluate model performance using cross-validation results from GridSearchCV.

    Args:
        cv_results_dict: Dictionary from GridSearchCV.cv_results_ for the best model
        split_id: Split indices array
        class_mapping: Dictionary mapping class IDs to class names (defaults to DEFAULT_CLASS_MAPPING)
        outdir: Output directory path. If None, saves to current directory

    Returns:
        Dictionary containing CV results
    """
    if class_mapping is None:
        class_mapping = DEFAULT_CLASS_MAPPING
    logger.info("Starting cross-validation evaluation using GridSearchCV results")

    # Extract CV scores from GridSearchCV results
    # GridSearchCV stores fold scores as split0_test_score, split1_test_score, etc.
    cv_scores = []
    fold_idx = 0
    while f"split{fold_idx}_test_score" in cv_results_dict:
        cv_scores.append(cv_results_dict[f"split{fold_idx}_test_score"])
        fold_idx += 1

    cv_scores = np.array(cv_scores)
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)

    logger.info(f"CV balanced_accuracy: {cv_mean:.4f} ± {cv_std:.4f}")

    # Save results
    if outdir:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        # Save CV scores summary
        cv_summary_path = outdir / "cv_summary.txt"
        with open(cv_summary_path, "w") as f:
            f.write("Cross-Validation Results\n")
            f.write("=" * 60 + "\n\n")
            f.write("Metric: balanced_accuracy\n")
            f.write(f"Mean CV Score: {cv_mean:.4f}\n")
            f.write(f"Std CV Score: {cv_std:.4f}\n\n")
            f.write("Per-fold scores:\n")
            for i, score in enumerate(cv_scores):
                f.write(f"  Fold {i}: {score:.4f}\n")
        logger.info(f"CV summary saved to {cv_summary_path}")

    logger.info("Cross-validation evaluation complete")

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "cv_scores": cv_scores,
    }


def evaluate_cv_performance_detailed(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splitter,
    class_mapping: dict,
    outdir: Path | None = None,
) -> dict:
    """
    Evaluate model performance using cross-validation with detailed per-fold metrics.

    This function reruns cross-validation to compute detailed per-fold, per-class
    metrics including precision, recall, f1-score, and support. It provides comprehensive
    analysis of model performance across classes and folds.

    Args:
        model: Unfitted sklearn pipeline or estimator
        X_train: Training features
        y_train: Training labels
        cv_splitter: Cross-validation splitter (e.g., PredefinedSplit)
        class_mapping: Dictionary mapping class IDs to class names
        outdir: Output directory path. If None, saves to current directory

    Returns:
        Dictionary containing detailed CV results
    """
    logger.info("Starting cross-validation evaluation with detailed per-fold metrics")

    # Get predictions for all folds
    logger.info("Computing cross-validated predictions")
    y_pred_cv = cross_val_predict(model, X_train, y_train, cv=cv_splitter, n_jobs=-1)

    # Compute overall CV metrics using cross_validate
    logger.info("Computing cross-validation scores")
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv_splitter,
        scoring="balanced_accuracy",
        n_jobs=-1,
        return_train_score=False,
    )

    # Calculate mean and std of CV scores
    cv_scores = cv_results["test_score"]
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)

    logger.info(f"CV balanced_accuracy: {cv_mean:.4f} ± {cv_std:.4f}")

    # Generate classification report for all CV predictions
    labels = list(class_mapping.keys())
    target_names = list(class_mapping.values())

    # Get classification report as dict to extract per-class metrics
    cv_report_dict = classification_report(
        y_train, y_pred_cv, labels=labels, target_names=target_names, output_dict=True
    )

    # Compute per-fold per-class support to detect class imbalance issues
    logger.info("Computing per-fold per-class support")
    fold_support = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        cv_splitter.split(X_train, y_train)
    ):
        X_val_fold = X_train[val_idx]
        y_val_fold = y_train[val_idx]

        # Fit model on this fold's training data and predict on validation
        y_pred_fold = model.fit(X_train[train_idx], y_train[train_idx]).predict(
            X_val_fold
        )

        # Get classification report for this fold
        fold_report = classification_report(
            y_val_fold,
            y_pred_fold,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )

        # Extract support and metrics per class
        fold_data = {"fold": fold_idx}
        for _, class_name in class_mapping.items():
            if class_name in fold_report:
                support = fold_report[class_name]["support"]
                fold_data[f"{class_name}_support"] = support

                # Set metrics to NaN if support is 0 (undefined/meaningless metrics)
                if support == 0:
                    fold_data[f"{class_name}_precision"] = np.nan
                    fold_data[f"{class_name}_recall"] = np.nan
                    fold_data[f"{class_name}_f1"] = np.nan
                else:
                    fold_data[f"{class_name}_precision"] = fold_report[class_name][
                        "precision"
                    ]
                    fold_data[f"{class_name}_recall"] = fold_report[class_name][
                        "recall"
                    ]
                    fold_data[f"{class_name}_f1"] = fold_report[class_name]["f1-score"]
            else:
                # Class not in fold at all
                fold_data[f"{class_name}_support"] = 0
                fold_data[f"{class_name}_precision"] = np.nan
                fold_data[f"{class_name}_recall"] = np.nan
                fold_data[f"{class_name}_f1"] = np.nan

        fold_support.append(fold_data)

    # Convert to DataFrame for easy analysis
    fold_support_df = pd.DataFrame(fold_support)

    # Log CV results
    logger.info("\nCross-validation classification report:")
    cv_report_str = classification_report(
        y_train, y_pred_cv, labels=labels, target_names=target_names
    )
    print(cv_report_str)

    # Check for classes with low or zero support in any fold
    logger.info("\nChecking for class imbalance across folds:")
    min_support_threshold = 10  # Threshold for reliable metrics
    for class_name in class_mapping.values():
        support_col = f"{class_name}_support"
        if support_col in fold_support_df.columns:
            zero_folds = (fold_support_df[support_col] == 0).sum()
            low_support_folds = (
                (fold_support_df[support_col] > 0)
                & (fold_support_df[support_col] < min_support_threshold)
            ).sum()

            if zero_folds > 0:
                logger.warning(
                    f"Class '{class_name}' has zero support in {zero_folds} fold(s)"
                )
            if low_support_folds > 0:
                logger.warning(
                    f"Class '{class_name}' has low support (<{min_support_threshold}) "
                    f"in {low_support_folds} fold(s) - metrics may be unreliable"
                )

    # Save results
    if outdir:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        # Save CV scores summary
        cv_summary_path = outdir / "cv_summary_detailed.txt"
        with open(cv_summary_path, "w") as f:
            f.write("Detailed Cross-Validation Results\n")
            f.write("=" * 60 + "\n\n")
            f.write("Metric: balanced_accuracy\n")
            f.write(f"Mean CV Score: {cv_mean:.4f}\n")
            f.write(f"Std CV Score: {cv_std:.4f}\n\n")
            f.write("Per-fold scores:\n")
            for i, score in enumerate(cv_scores):
                f.write(f"  Fold {i}: {score:.4f}\n")
            f.write("\n" + "=" * 60 + "\n\n")
            f.write("Classification Report (Cross-Validation):\n")
            f.write(cv_report_str)
        logger.info(f"Detailed CV summary saved to {cv_summary_path}")

        # Save per-fold support and metrics
        fold_support_path = outdir / "cv_per_fold_metrics.csv"
        fold_support_df.to_csv(fold_support_path, index=False)
        logger.info(f"Per-fold metrics saved to {fold_support_path}")

        # Save aggregated per-class statistics (with support-weighted metrics)
        per_class_stats = []
        for class_name in class_mapping.values():
            support_col = f"{class_name}_support"
            precision_col = f"{class_name}_precision"
            recall_col = f"{class_name}_recall"
            f1_col = f"{class_name}_f1"

            if support_col in fold_support_df.columns:
                # Get support values
                supports = fold_support_df[support_col].values

                # Compute unweighted statistics (using nanmean/nanstd to ignore NaN values)
                stats = {
                    "class": class_name,
                    "support_mean": fold_support_df[support_col].mean(),
                    "support_std": fold_support_df[support_col].std(),
                    "support_min": fold_support_df[support_col].min(),
                    "support_max": fold_support_df[support_col].max(),
                    "precision_mean": fold_support_df[
                        precision_col
                    ].mean(),  # pandas mean ignores NaN by default
                    "precision_std": fold_support_df[precision_col].std(),
                    "recall_mean": fold_support_df[recall_col].mean(),
                    "recall_std": fold_support_df[recall_col].std(),
                    "f1_mean": fold_support_df[f1_col].mean(),
                    "f1_std": fold_support_df[f1_col].std(),
                }

                # Add support-weighted metrics (only for folds with support > 0)
                # NaN values are automatically excluded from weighted sum
                valid_mask = ~fold_support_df[precision_col].isna()
                valid_supports = supports[valid_mask]
                valid_total_support = valid_supports.sum()

                if valid_total_support > 0:
                    valid_weights = valid_supports / valid_total_support
                    stats["precision_weighted"] = (
                        fold_support_df[precision_col][valid_mask] * valid_weights
                    ).sum()
                    stats["recall_weighted"] = (
                        fold_support_df[recall_col][valid_mask] * valid_weights
                    ).sum()
                    stats["f1_weighted"] = (
                        fold_support_df[f1_col][valid_mask] * valid_weights
                    ).sum()
                else:
                    stats["precision_weighted"] = np.nan
                    stats["recall_weighted"] = np.nan
                    stats["f1_weighted"] = np.nan

                per_class_stats.append(stats)

        per_class_stats_df = pd.DataFrame(per_class_stats)
        per_class_stats_path = outdir / "cv_per_class_statistics.csv"
        per_class_stats_df.to_csv(per_class_stats_path, index=False)
        logger.info(f"Per-class statistics saved to {per_class_stats_path}")

    logger.info("Detailed cross-validation evaluation complete")

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "cv_scores": cv_scores,
        "cv_predictions": y_pred_cv,
        "cv_report": cv_report_dict,
        "fold_support_df": fold_support_df,
    }


def evaluate_test_set(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    outdir: Path | None = None,
    save_csv: bool = True,
) -> dict:
    """
    Evaluate model performance on test set with confusion matrix and classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names in order of model classes
        outdir: Output directory path. If None, saves to current directory
        save_csv: Whether to save confusion matrix as CSV

    Returns:
        Dictionary containing test set evaluation results
    """
    logger.info("Starting test set evaluation")

    # Create class mapping from class names
    # Assume class names correspond to model.classes_ in order
    class_mapping = {i + 1: name for i, name in enumerate(class_names)}

    # Confusion matrix
    cm = plot_confusion_matrix(
        y_true, y_pred, class_mapping, outdir=outdir, filename="confusion_matrix.png"
    )

    # Save confusion matrix as CSV
    if save_csv:
        save_confusion_matrix_csv(cm, class_mapping, outdir=outdir)

    # Classification report
    report = print_classification_report(y_true, y_pred, class_mapping, outdir=outdir)

    logger.info("Test set evaluation complete")

    return {
        "predictions": y_pred,
        "confusion_matrix": cm,
        "classification_report": report,
    }
