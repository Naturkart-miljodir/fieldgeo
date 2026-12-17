#!/usr/bin/env python
"""
Compare results from multiple experiments.

This script:
1. Scans all experiment result directories
2. Extracts metrics from evaluation files
3. Generates comparison tables (CSV + markdown)
4. Creates visualization plots (boxplots for CV results)

Usage:
    uv run python compare_experiments.py                      # Compare all experiments
    uv run python compare_experiments.py exp001 exp002        # Compare specific experiments
    uv run python compare_experiments.py --no-plots           # Skip generating plots
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from loguru import logger


# Get paths relative to this script's location
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_EXPERIMENTS_FILE = SCRIPT_DIR / "configs" / "experiments_fjell_2025q4.yaml"
OUTPUT_DIR_BASE = PROJECT_ROOT / "results" / "comparisons"
DEFAULT_MIN_SUPPORT = 10  # Minimum samples per class per fold for reliable metrics


def load_experiments(experiments_file):
    """Load experiments from YAML file."""
    if not experiments_file.exists():
        logger.error(f"Experiments file not found: {experiments_file}")
        sys.exit(1)

    with open(experiments_file) as f:
        data = yaml.safe_load(f)

    return data.get("experiments", {})


def parse_cv_summary(summary_file):
    """Parse CV summary text file."""
    if not summary_file.exists():
        logger.warning(f"CV summary not found: {summary_file}")
        return None

    with open(summary_file) as f:
        content = f.read()

    # Extract mean and std CV scores
    mean_match = re.search(r"Mean CV Score:\s+([\d.]+)", content)
    std_match = re.search(r"Std CV Score:\s+([\d.]+)", content)

    if not mean_match or not std_match:
        logger.warning(f"Could not parse CV scores from {summary_file}")
        return None

    # Extract per-fold scores
    fold_scores = []
    fold_pattern = r"Fold \d+:\s+([\d.]+)"
    for match in re.finditer(fold_pattern, content):
        fold_scores.append(float(match.group(1)))

    return {
        "cv_mean": float(mean_match.group(1)),
        "cv_std": float(std_match.group(1)),
        "fold_scores": fold_scores,
    }


def parse_per_class_statistics(stats_file):
    """Parse per-class statistics CSV."""
    if not stats_file.exists():
        logger.warning(f"Per-class statistics not found: {stats_file}")
        return None

    df = pd.read_csv(stats_file)
    return df


def parse_per_fold_metrics(fold_metrics_file):
    """Parse per-fold per-class metrics CSV."""
    if not fold_metrics_file.exists():
        logger.warning(f"Per-fold metrics not found: {fold_metrics_file}")
        return None

    df = pd.read_csv(fold_metrics_file)
    return df


def filter_low_support_metrics(per_fold_df, min_support=10):
    """
    Filter out metrics from folds with insufficient class support.

    Returns filtered dataframe and dict with valid fold counts per class.
    """
    if per_fold_df is None:
        return None, {}

    # Get class names from column names (format: CLASS_support, CLASS_f1, etc.)
    support_cols = [col for col in per_fold_df.columns if col.endswith("_support")]
    class_names = [col.replace("_support", "") for col in support_cols]

    filtered_df = per_fold_df.copy()
    valid_fold_counts = {}

    # For each class, set metrics to NaN where support < min_support
    for class_name in class_names:
        support_col = f"{class_name}_support"
        if support_col in filtered_df.columns:
            low_support_mask = filtered_df[support_col] < min_support

            # Count valid folds
            valid_fold_counts[class_name] = (~low_support_mask).sum()

            # Set all metrics for this class to NaN where support is too low
            metric_cols = [
                col
                for col in filtered_df.columns
                if col.startswith(f"{class_name}_") and col != support_col
            ]
            for metric_col in metric_cols:
                filtered_df.loc[low_support_mask, metric_col] = np.nan

    return filtered_df, valid_fold_counts


def parse_classification_report(report_file):
    """Parse classification report text file to extract test metrics (macro avg and per-class)."""
    if not report_file.exists():
        logger.warning(f"Classification report not found: {report_file}")
        return None

    with open(report_file) as f:
        content = f.read()

    # Extract macro avg metrics
    macro_pattern = r"macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)"
    match = re.search(macro_pattern, content)

    if not match:
        logger.warning(f"Could not parse macro avg from {report_file}")
        return None

    result = {
        "test_precision": float(match.group(1)),
        "test_recall": float(match.group(2)),  # This is balanced accuracy
        "test_balanced_accuracy": float(match.group(2)),  # Same as recall for macro avg
        "test_f1": float(match.group(3)),
        "test_support": int(match.group(4)),
    }

    # Extract per-class metrics
    # Pattern: class_name    precision    recall    f1-score    support
    # Skip lines with "accuracy", "macro avg", "weighted avg"
    per_class_metrics = {}
    lines = content.split("\n")
    for line in lines:
        # Match lines that start with text followed by numeric values
        class_pattern = r"^\s*(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)"
        match = re.match(class_pattern, line)
        if match:
            class_name = match.group(1)
            # Skip summary rows
            if class_name in ["accuracy", "macro", "weighted"]:
                continue
            per_class_metrics[class_name] = {
                "precision": float(match.group(2)),
                "recall": float(match.group(3)),
                "f1": float(match.group(4)),
                "support": int(match.group(5)),
            }

    if per_class_metrics:
        result["per_class"] = per_class_metrics

    return result


def extract_experiment_metrics(exp_id, exp_data, min_support=10):
    """Extract all metrics for a single experiment."""
    # Get results_dir from experiment config
    results_dir = Path(exp_data.get("results_dir", "results"))
    exp_dir = results_dir / exp_id / "model_eval"

    if not exp_dir.exists():
        logger.warning(f"Experiment results not found: {exp_dir}")
        return None

    metrics = {
        "experiment_id": exp_id,
        "description": exp_data.get("description", ""),
        "config_file": exp_data.get("config_file", ""),
        "date_run": exp_data.get("date_run", ""),
        "model_class": exp_data.get("model_class", ""),
        "num_classes": exp_data.get("num_classes", 0),
    }

    # Parse CV summary (use detailed version if available, fallback to simple)
    cv_summary_path = exp_dir / "cv_summary_detailed.txt"
    if not cv_summary_path.exists():
        cv_summary_path = exp_dir / "cv_summary.txt"
    cv_data = parse_cv_summary(cv_summary_path)
    if cv_data:
        metrics["cv_balanced_accuracy_mean"] = cv_data["cv_mean"]
        metrics["cv_balanced_accuracy_std"] = cv_data["cv_std"]
        metrics["fold_scores"] = cv_data["fold_scores"]

    # Parse per-fold metrics and apply support filtering
    per_fold_df = parse_per_fold_metrics(exp_dir / "cv_per_fold_metrics.csv")
    if per_fold_df is not None:
        # Apply min support filtering
        filtered_fold_df, valid_fold_counts = filter_low_support_metrics(
            per_fold_df, min_support
        )
        metrics["per_fold_metrics"] = filtered_fold_df
        metrics["valid_fold_counts"] = valid_fold_counts

        # Log classes with low support issues
        total_folds = len(filtered_fold_df)
        for class_name, valid_count in valid_fold_counts.items():
            if valid_count < total_folds:
                logger.warning(
                    f"[{exp_id}] Class {class_name}: only {valid_count}/{total_folds} folds "
                    f"have support >= {min_support}"
                )

    # Parse per-class statistics (now computed from filtered per-fold metrics)
    per_class_df = parse_per_class_statistics(exp_dir / "cv_per_class_statistics.csv")
    if per_class_df is not None:
        metrics["per_class_stats"] = per_class_df

        # Recompute macro-averaged metrics using filtered per-fold data if available
        if per_fold_df is not None:
            # Compute metrics from filtered fold data (ignoring NaN values)
            class_names = [
                col.replace("_f1", "")
                for col in filtered_fold_df.columns
                if col.endswith("_f1")
            ]

            f1_means = []
            precision_means = []
            recall_means = []

            for class_name in class_names:
                f1_values = filtered_fold_df[f"{class_name}_f1"].dropna()
                precision_values = filtered_fold_df[f"{class_name}_precision"].dropna()
                recall_values = filtered_fold_df[f"{class_name}_recall"].dropna()

                if len(f1_values) > 0:
                    f1_means.append(f1_values.mean())
                if len(precision_values) > 0:
                    precision_means.append(precision_values.mean())
                if len(recall_values) > 0:
                    recall_means.append(recall_values.mean())

            # Macro-average across classes (excluding those with no valid folds)
            metrics["cv_f1_mean"] = np.mean(f1_means) if f1_means else 0.0
            metrics["cv_f1_std"] = np.std(f1_means) if f1_means else 0.0
            metrics["cv_precision_mean"] = (
                np.mean(precision_means) if precision_means else 0.0
            )
            metrics["cv_precision_std"] = (
                np.std(precision_means) if precision_means else 0.0
            )
            metrics["cv_recall_mean"] = np.mean(recall_means) if recall_means else 0.0
            metrics["cv_recall_std"] = np.std(recall_means) if recall_means else 0.0
        else:
            # Fall back to per-class statistics if per-fold not available
            metrics["cv_f1_mean"] = per_class_df["f1_mean"].mean()
            metrics["cv_f1_std"] = per_class_df["f1_mean"].std()
            metrics["cv_precision_mean"] = per_class_df["precision_mean"].mean()
            metrics["cv_precision_std"] = per_class_df["precision_mean"].std()
            metrics["cv_recall_mean"] = per_class_df["recall_mean"].mean()
            metrics["cv_recall_std"] = per_class_df["recall_mean"].std()

    # Parse CV holdout test classification report from model_eval directory
    cv_holdout_test_data = parse_classification_report(
        exp_dir / "classification_report.txt"
    )
    if cv_holdout_test_data:
        # Store macro-averaged CV holdout test metrics
        metrics["cv_holdout_test_precision"] = cv_holdout_test_data.get(
            "test_precision"
        )
        metrics["cv_holdout_test_recall"] = cv_holdout_test_data.get("test_recall")
        metrics["cv_holdout_test_balanced_accuracy"] = cv_holdout_test_data.get(
            "test_balanced_accuracy"
        )
        metrics["cv_holdout_test_f1"] = cv_holdout_test_data.get("test_f1")
        metrics["cv_holdout_test_support"] = cv_holdout_test_data.get("test_support")

        # Store per-class CV holdout test metrics if available
        if "per_class" in cv_holdout_test_data:
            metrics["cv_holdout_test_per_class"] = cv_holdout_test_data["per_class"]

    # Parse test results from all test_results_* directories
    exp_base_dir = results_dir / exp_id
    test_results_dirs = sorted(exp_base_dir.glob("test_results_*"))

    # Store all test dataset metrics in a dict keyed by dataset name
    metrics["test_datasets"] = {}

    for test_dir in test_results_dirs:
        # Extract dataset name from directory (e.g., "test_results_ano" -> "ano")
        dataset_name = test_dir.name.replace("test_results_", "")

        test_data = parse_classification_report(test_dir / "classification_report.txt")
        if test_data:
            metrics["test_datasets"][dataset_name] = {
                "precision": test_data.get("test_precision"),
                "recall": test_data.get("test_recall"),
                "balanced_accuracy": test_data.get("test_balanced_accuracy"),
                "f1": test_data.get("test_f1"),
                "support": test_data.get("test_support"),
            }

            # Store per-class metrics if available
            if "per_class" in test_data:
                metrics["test_datasets"][dataset_name]["per_class"] = test_data["per_class"]

            logger.info(f"  Found test results for dataset: {dataset_name}")

    # Keep legacy "independent_test" and "test" fields for backward compatibility
    # Use first test dataset alphabetically if available
    if metrics["test_datasets"]:
        first_dataset = sorted(metrics["test_datasets"].keys())[0]
        first_data = metrics["test_datasets"][first_dataset]

        metrics["independent_test_precision"] = first_data["precision"]
        metrics["independent_test_recall"] = first_data["recall"]
        metrics["independent_test_balanced_accuracy"] = first_data["balanced_accuracy"]
        metrics["independent_test_f1"] = first_data["f1"]
        metrics["independent_test_support"] = first_data["support"]

        if "per_class" in first_data:
            metrics["independent_test_per_class"] = first_data["per_class"]

        # Legacy "test" fields
        metrics["test_precision"] = first_data["precision"]
        metrics["test_recall"] = first_data["recall"]
        metrics["test_balanced_accuracy"] = first_data["balanced_accuracy"]
        metrics["test_f1"] = first_data["f1"]
        metrics["test_support"] = first_data["support"]

        if "per_class" in first_data:
            metrics["test_per_class"] = first_data["per_class"]

    return metrics


def create_comparison_table(all_metrics):
    """Create comparison table from all experiment metrics."""
    # Collect all unique test dataset names across all experiments
    all_test_datasets = set()
    for metrics in all_metrics:
        if "test_datasets" in metrics:
            all_test_datasets.update(metrics["test_datasets"].keys())

    all_test_datasets = sorted(all_test_datasets)

    rows = []
    for metrics in all_metrics:
        row = {
            # Metadata
            "experiment_id": metrics["experiment_id"],
            "description": metrics["description"],
            "date_run": metrics.get("date_run", "N/A"),
            # CV metrics - mean values
            "cv_balanced_acc_mean": metrics.get("cv_balanced_accuracy_mean", 0.0),
            "cv_balanced_acc_std": metrics.get("cv_balanced_accuracy_std", 0.0),
            "cv_f1_macro_mean": metrics.get("cv_f1_mean", 0.0),
            "cv_f1_macro_std": metrics.get("cv_f1_std", 0.0),
            "cv_precision_mean": metrics.get("cv_precision_mean", 0.0),
            "cv_precision_std": metrics.get("cv_precision_std", 0.0),
            "cv_recall_mean": metrics.get("cv_recall_mean", 0.0),
            "cv_recall_std": metrics.get("cv_recall_std", 0.0),
            # CV Holdout Test metrics (same dataset, left-out during CV)
            "cv_holdout_test_balanced_acc": metrics.get(
                "cv_holdout_test_balanced_accuracy", 0.0
            ),
            "cv_holdout_test_f1": metrics.get("cv_holdout_test_f1", 0.0),
        }

        # Add columns for each test dataset dynamically
        test_datasets = metrics.get("test_datasets", {})
        for dataset_name in all_test_datasets:
            if dataset_name in test_datasets:
                row[f"test_{dataset_name}_balanced_acc"] = test_datasets[dataset_name].get("balanced_accuracy", 0.0)
                row[f"test_{dataset_name}_f1"] = test_datasets[dataset_name].get("f1", 0.0)
            else:
                row[f"test_{dataset_name}_balanced_acc"] = 0.0
                row[f"test_{dataset_name}_f1"] = 0.0

        # Legacy fields (for backward compatibility) - use first dataset alphabetically
        row["independent_test_balanced_acc"] = metrics.get("independent_test_balanced_accuracy", 0.0)
        row["independent_test_f1"] = metrics.get("independent_test_f1", 0.0)
        row["test_balanced_acc"] = metrics.get("test_balanced_accuracy", 0.0)
        row["test_f1"] = metrics.get("test_f1", 0.0)
        row["test_precision"] = metrics.get("test_precision", 0.0)
        row["test_recall"] = metrics.get("test_recall", 0.0)

        rows.append(row)

    return pd.DataFrame(rows), all_test_datasets


def save_comparison_table(df, all_test_datasets, output_dir):
    """Save comparison table to CSV and markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV with separate columns for mean and std
    csv_path = output_dir / "experiments_comparison.csv"
    df.to_csv(csv_path, index=False)
    logger.success(f"Saved comparison CSV: {csv_path}")

    # Save markdown with human-readable ± format
    md_path = output_dir / "experiments_comparison.md"
    with open(md_path, "w") as f:
        f.write("# Experiment Comparison\n\n")
        f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Create a display-friendly version with ± notation
        df_display = df.copy()
        df_display = df_display.rename(
            columns={
                "experiment_id": "Experiment ID",
                "description": "Description",
                "date_run": "Date",
            }
        )

        # Combine mean and std columns with ± for display
        df_display["CV Balanced Acc"] = df.apply(
            lambda row: f"{row['cv_balanced_acc_mean']:.4f} ± {row['cv_balanced_acc_std']:.4f}",
            axis=1,
        )
        df_display["CV F1 (macro)"] = df.apply(
            lambda row: f"{row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f}",
            axis=1,
        )
        df_display["CV Precision"] = df.apply(
            lambda row: f"{row['cv_precision_mean']:.4f} ± {row['cv_precision_std']:.4f}",
            axis=1,
        )
        df_display["CV Recall"] = df.apply(
            lambda row: f"{row['cv_recall_mean']:.4f} ± {row['cv_recall_std']:.4f}",
            axis=1,
        )
        df_display["CV Holdout Test Bal Acc"] = df[
            "cv_holdout_test_balanced_acc"
        ].apply(lambda x: f"{x:.4f}")
        df_display["CV Holdout Test F1"] = df["cv_holdout_test_f1"].apply(
            lambda x: f"{x:.4f}"
        )

        # Add columns for each test dataset
        for dataset_name in all_test_datasets:
            df_display[f"Test {dataset_name} Bal Acc"] = df[
                f"test_{dataset_name}_balanced_acc"
            ].apply(lambda x: f"{x:.4f}")
            df_display[f"Test {dataset_name} F1"] = df[
                f"test_{dataset_name}_f1"
            ].apply(lambda x: f"{x:.4f}")

        # Build columns list dynamically
        cols_to_display = [
            "Experiment ID",
            "Description",
            "Date",
            "CV Balanced Acc",
            "CV F1 (macro)",
            "CV Holdout Test Bal Acc",
            "CV Holdout Test F1",
        ]

        # Add test dataset columns
        for dataset_name in all_test_datasets:
            cols_to_display.append(f"Test {dataset_name} Bal Acc")
            cols_to_display.append(f"Test {dataset_name} F1")

        df_display = df_display[cols_to_display]

        # Try to use tabulate if available, otherwise use simple format
        try:
            f.write(df_display.to_markdown(index=False))
        except ImportError:
            logger.warning("tabulate not installed, using simple markdown format")
            # Simple markdown table format
            f.write("| " + " | ".join(df_display.columns) + " |\n")
            f.write("| " + " | ".join(["---"] * len(df_display.columns)) + " |\n")
            for _, row in df_display.iterrows():
                f.write("| " + " | ".join(str(v) for v in row.values) + " |\n")

        f.write("\n")
    logger.success(f"Saved comparison markdown: {md_path}")


def plot_cv_boxplots(all_metrics, output_dir):
    """Create boxplots comparing CV fold scores across experiments, with test balanced accuracy overlay."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter experiments that have fold scores
    experiments_with_folds = [
        m for m in all_metrics if "fold_scores" in m and len(m["fold_scores"]) > 0
    ]

    if not experiments_with_folds:
        logger.warning("No experiments with fold scores found. Skipping boxplot.")
        return

    # Prepare data for boxplot
    exp_ids = [m["experiment_id"] for m in experiments_with_folds]
    fold_scores_list = [m["fold_scores"] for m in experiments_with_folds]

    # Create figure
    fig, ax = plt.subplots(figsize=(max(10, len(exp_ids) * 1.5), 6))

    # Create boxplot
    bp = ax.boxplot(
        fold_scores_list,
        tick_labels=exp_ids,
        patch_artist=True,
        showmeans=True,
        meanline=True,
    )

    # Customize colors
    colors = plt.cm.Set3(range(len(exp_ids)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Overlay CV holdout test balanced accuracy scores as red diamonds
    cv_holdout_test_scores = []
    cv_holdout_x_positions = []
    for i, m in enumerate(experiments_with_folds, start=1):
        if (
            "cv_holdout_test_balanced_accuracy" in m
            and m["cv_holdout_test_balanced_accuracy"] > 0
        ):
            cv_holdout_test_scores.append(m["cv_holdout_test_balanced_accuracy"])
            cv_holdout_x_positions.append(i)

    if cv_holdout_test_scores:
        ax.scatter(
            cv_holdout_x_positions,
            cv_holdout_test_scores,
            color="crimson",
            marker="D",
            s=150,
            zorder=10,
            edgecolors="black",
            linewidths=1.5,
            label="CV Holdout Test Bal Acc (same dataset)",
        )

    # Collect all unique test dataset names
    all_test_datasets = set()
    for m in experiments_with_folds:
        if "test_datasets" in m:
            all_test_datasets.update(m["test_datasets"].keys())

    all_test_datasets = sorted(all_test_datasets)

    # Define markers and colors for test datasets
    test_markers = ["*", "^", "s", "p", "h", "D", "v", "<", ">", "8"]
    test_colors = ["gold", "dodgerblue", "limegreen", "orange", "mediumpurple", "hotpink", "cyan", "yellow", "magenta", "lightcoral"]

    # Overlay test results for each dataset
    test_dataset_plots = {}
    for idx, dataset_name in enumerate(all_test_datasets):
        test_scores = []
        test_x_positions = []

        for i, m in enumerate(experiments_with_folds, start=1):
            test_datasets = m.get("test_datasets", {})
            if dataset_name in test_datasets:
                bal_acc = test_datasets[dataset_name].get("balanced_accuracy", 0)
                if bal_acc > 0:
                    test_scores.append(bal_acc)
                    test_x_positions.append(i)

        if test_scores:
            marker = test_markers[idx % len(test_markers)]
            color = test_colors[idx % len(test_colors)]

            ax.scatter(
                test_x_positions,
                test_scores,
                color=color,
                marker=marker,
                s=250 if marker == "*" else 150,
                zorder=10,
                edgecolors="black",
                linewidths=1.5,
                label=f"Test {dataset_name} Bal Acc",
            )
            test_dataset_plots[dataset_name] = (marker, color)

    # Get number of classes from first experiment
    n_classes = experiments_with_folds[0].get("num_classes") or 0

    # Add labels and title
    ax.set_xlabel("Experiment ID", fontsize=12)
    ax.set_ylabel("Balanced Accuracy Score", fontsize=12)

    # Build title with test dataset info
    test_datasets_str = ", ".join(all_test_datasets) if all_test_datasets else "no external test"
    title = f"Cross-Validation Performance Comparison\n(CV Balanced Accuracy + Holdout Test + Test Datasets: {test_datasets_str})"
    if n_classes > 0:
        title += f"\n{n_classes} classes"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Add legend explaining boxplot elements
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color="orange", linewidth=2, label="CV Median"),
        Line2D([0], [0], color="green", linewidth=2, linestyle="--", label="CV Mean"),
        Line2D([0], [0], color="black", linewidth=1, label="Whiskers (1.5×IQR)"),
    ]

    # Add CV holdout test to legend if we have data
    if cv_holdout_test_scores:
        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor="crimson",
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=1.5,
                linestyle="",
                label="CV Holdout Test (same dataset)",
            )
        )

    # Add test dataset markers to legend
    for dataset_name, (marker, color) in test_dataset_plots.items():
        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="w",
                markerfacecolor=color,
                markersize=12 if marker == "*" else 8,
                markeredgecolor="black",
                markeredgewidth=1.5,
                linestyle="",
                label=f"Test {dataset_name}",
            )
        )

    ax.legend(
        handles=legend_elements, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=10
    )

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    # Save figure
    plot_path = output_dir / "cv_boxplot_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.success(f"Saved CV boxplot: {plot_path}")


def plot_per_class_comparison(all_metrics, output_dir, min_support=10):
    """Create per-class F1 score comparison with horizontal boxplots showing fold distributions and test results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter experiments that have per-fold metrics
    experiments_with_folds = [m for m in all_metrics if "per_fold_metrics" in m]

    if not experiments_with_folds:
        logger.warning(
            "No experiments with per-fold metrics found. Skipping per-class plot."
        )
        return

    # Get all class names from the first experiment
    first_fold_df = experiments_with_folds[0]["per_fold_metrics"]
    # Extract class names from column names (format: CLASS_f1)
    class_columns = [col for col in first_fold_df.columns if col.endswith("_f1")]
    class_names = [col.replace("_f1", "") for col in class_columns]

    if not class_names:
        logger.warning("No class F1 columns found in per-fold metrics.")
        return

    # Prepare data: for each class, collect F1 scores across all folds for each experiment
    exp_ids = [m["experiment_id"] for m in experiments_with_folds]
    n_experiments = len(exp_ids)
    n_classes = len(class_names)

    # Create figure with horizontal orientation (larger size for better readability)
    fig, ax = plt.subplots(figsize=(14, max(10, n_classes * 0.8)))

    # Colors for different experiments
    colors = plt.cm.Set3(range(n_experiments))

    # Position for each class on y-axis
    y_positions = np.arange(n_classes)
    box_height = 0.8 / n_experiments  # Height of each box within a class

    # Collect all boxplot data
    all_bp_data = []
    all_positions = []
    all_colors = []

    for exp_idx, (m, exp_id) in enumerate(zip(experiments_with_folds, exp_ids)):
        fold_df = m["per_fold_metrics"]

        for class_idx, class_name in enumerate(class_names):
            f1_col = f"{class_name}_f1"
            if f1_col in fold_df.columns:
                # Get F1 scores across all folds for this class
                fold_f1_scores = fold_df[f1_col].dropna().values
                if len(fold_f1_scores) > 0:
                    all_bp_data.append(fold_f1_scores)
                    # Offset position based on experiment index
                    offset = (exp_idx - n_experiments / 2 + 0.5) * box_height
                    all_positions.append(y_positions[class_idx] + offset)
                    all_colors.append(colors[exp_idx])

    # Create horizontal boxplot
    bp = ax.boxplot(
        all_bp_data,
        positions=all_positions,
        vert=False,  # Horizontal orientation
        widths=box_height * 0.9,
        patch_artist=True,
        showmeans=True,
        meanline=False,
        meanprops=dict(
            marker="o", markerfacecolor="green", markersize=4, markeredgecolor="green"
        ),
        medianprops=dict(color="black", linewidth=1.5),
    )

    # Color the boxes
    for patch, color in zip(bp["boxes"], all_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Overlay CV holdout test F1 scores as red diamonds
    cv_holdout_x_positions = []
    cv_holdout_y_positions = []

    for exp_idx, (m, exp_id) in enumerate(zip(experiments_with_folds, exp_ids)):
        # Check if CV holdout test per-class metrics are available
        cv_holdout_data = m.get("cv_holdout_test_per_class", {})
        if cv_holdout_data:
            for class_idx, class_name in enumerate(class_names):
                if (
                    class_name in cv_holdout_data
                    and "f1" in cv_holdout_data[class_name]
                ):
                    cv_holdout_f1 = cv_holdout_data[class_name]["f1"]
                    # Position the marker at the same vertical offset as the CV boxplot
                    offset = (exp_idx - n_experiments / 2 + 0.5) * box_height
                    cv_holdout_y_positions.append(y_positions[class_idx] + offset)
                    cv_holdout_x_positions.append(cv_holdout_f1)

    # Plot CV holdout test results as red diamonds
    if cv_holdout_x_positions:
        ax.scatter(
            cv_holdout_x_positions,
            cv_holdout_y_positions,
            marker="D",
            s=100,
            color="crimson",
            edgecolors="black",
            linewidths=1.5,
            zorder=10,
            label="CV Holdout Test (same dataset)",
        )

    # Collect all unique test dataset names
    all_test_datasets = set()
    for m in experiments_with_folds:
        if "test_datasets" in m:
            all_test_datasets.update(m["test_datasets"].keys())

    all_test_datasets = sorted(all_test_datasets)

    # Define markers and colors for test datasets
    test_markers = ["*", "^", "s", "p", "h", "D", "v", "<", ">", "8"]
    test_colors = ["gold", "dodgerblue", "limegreen", "orange", "mediumpurple", "hotpink", "cyan", "yellow", "magenta", "lightcoral"]

    # Overlay test results for each dataset
    test_dataset_plots = {}
    for idx, dataset_name in enumerate(all_test_datasets):
        test_x_positions = []
        test_y_positions = []

        for exp_idx, (m, exp_id) in enumerate(zip(experiments_with_folds, exp_ids)):
            test_datasets = m.get("test_datasets", {})
            if dataset_name in test_datasets and "per_class" in test_datasets[dataset_name]:
                test_per_class_data = test_datasets[dataset_name]["per_class"]

                for class_idx, class_name in enumerate(class_names):
                    if (
                        class_name in test_per_class_data
                        and "f1" in test_per_class_data[class_name]
                    ):
                        test_f1 = test_per_class_data[class_name]["f1"]
                        # Position the marker at the same vertical offset as the CV boxplot
                        offset = (exp_idx - n_experiments / 2 + 0.5) * box_height
                        test_y_positions.append(y_positions[class_idx] + offset)
                        test_x_positions.append(test_f1)

        # Plot test results with dataset-specific marker and color
        if test_x_positions:
            marker = test_markers[idx % len(test_markers)]
            color = test_colors[idx % len(test_colors)]

            ax.scatter(
                test_x_positions,
                test_y_positions,
                marker=marker,
                s=200 if marker == "*" else 100,
                color=color,
                edgecolors="black",
                linewidths=1.5,
                zorder=10,
                label=f"Test {dataset_name}",
            )
            test_dataset_plots[dataset_name] = (marker, color)

    # Set y-axis labels with fold count information
    if "valid_fold_counts" in experiments_with_folds[0]:
        # Annotate with fold counts (show range across experiments if multiple)
        labeled_class_names = []
        for class_name in class_names:
            fold_counts = []
            for m in experiments_with_folds:
                if "valid_fold_counts" in m and class_name in m["valid_fold_counts"]:
                    fold_counts.append(m["valid_fold_counts"][class_name])

            if fold_counts:
                min_count = min(fold_counts)
                max_count = max(fold_counts)
                if min_count == max_count:
                    label = f"{class_name} ({min_count} folds)"
                else:
                    label = f"{class_name} ({min_count}-{max_count} folds)"
            else:
                label = class_name
            labeled_class_names.append(label)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labeled_class_names, fontsize=9)
    else:
        ax.set_yticks(y_positions)
        ax.set_yticklabels(class_names, fontsize=9)

    # Add support information as a column on the right side (outside plot area)
    # Collect support data for CV holdout and all test datasets
    support_text_list = []
    for class_name in class_names:
        support_lines = []

        # Get CV holdout support (average across experiments)
        cv_holdout_supports = []
        for m in experiments_with_folds:
            cv_holdout_data = m.get("cv_holdout_test_per_class", {})
            if cv_holdout_data and class_name in cv_holdout_data:
                if "support" in cv_holdout_data[class_name]:
                    cv_holdout_supports.append(cv_holdout_data[class_name]["support"])

        cv_support_str = (
            str(int(np.mean(cv_holdout_supports))) if cv_holdout_supports else "N/A"
        )
        support_lines.append(f"Holdout: {cv_support_str}")

        # Get support for each test dataset
        for dataset_name in all_test_datasets:
            test_supports = []
            for m in experiments_with_folds:
                test_datasets = m.get("test_datasets", {})
                if dataset_name in test_datasets and "per_class" in test_datasets[dataset_name]:
                    test_per_class = test_datasets[dataset_name]["per_class"]
                    if class_name in test_per_class and "support" in test_per_class[class_name]:
                        test_supports.append(test_per_class[class_name]["support"])

            test_support_str = (
                str(int(np.mean(test_supports))) if test_supports else "N/A"
            )
            support_lines.append(f"{dataset_name}: {test_support_str}")

        support_text = "\n".join(support_lines)
        support_text_list.append(support_text)

    # Add support text column using axes coordinates (outside the plot, but in the figure)
    # Use transform to place text in axes fraction coordinates
    from matplotlib.transforms import blended_transform_factory

    # x position in axes coordinates (1.02 = just outside right edge), y in data coordinates
    trans = blended_transform_factory(ax.transAxes, ax.transData)

    for idx, (y_pos, support_text) in enumerate(zip(y_positions, support_text_list)):
        ax.text(
            1.02,
            y_pos,
            support_text,
            fontsize=8,
            ha="left",
            va="center",
            transform=trans,
        )

    # Add "Support" header above the support column
    # After y-axis inversion, y=0 (min) appears at top, so header needs to be at negative y
    header_y_position = (
        min(y_positions) - 0.7
    )  # Position above the topmost class (after inversion)
    ax.text(
        1.02,
        header_y_position,
        "Support in test sets",
        fontsize=9,
        ha="left",
        va="center",
        fontweight="bold",
        transform=trans,
    )

    # Add dotted lines separating each class
    for i in range(1, n_classes):
        ax.axhline(
            y=y_positions[i] - 0.5,
            color="black",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8,
        )

    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_ylabel("Class", fontsize=12)

    # Build title with test dataset info
    test_datasets_str = ", ".join(all_test_datasets) if all_test_datasets else "no external test"
    ax.set_title(
        f"Per-Class F1 Score: CV Folds vs Holdout Test vs Test Datasets ({test_datasets_str})\n(CV excludes folds with class support < {min_support})",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.set_xlim(
        0, 1.0
    )  # Plot area from 0 to 1, support column is outside using transform

    # Add legend for experiments and boxplot elements (split into two boxes)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    # First legend: CV elements and test markers (on the left)
    marker_elements = [
        Line2D([0], [0], color="black", linewidth=1.5, label="CV Median"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="green",
            markersize=6,
            markeredgecolor="green",
            linestyle="",
            label="CV Mean",
        ),
    ]

    # Add CV holdout test marker explanation if we have data
    if cv_holdout_x_positions:
        marker_elements.append(
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor="crimson",
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=1.5,
                linestyle="",
                label="CV Holdout Test (same)",
            )
        )

    # Add test dataset marker explanations
    for dataset_name, (marker, color) in test_dataset_plots.items():
        marker_elements.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="w",
                markerfacecolor=color,
                markersize=12 if marker == "*" else 8,
                markeredgecolor="black",
                markeredgewidth=1.5,
                linestyle="",
                label=f"Test {dataset_name}",
            )
        )

    # Invert y-axis so first class is at the top
    ax.invert_yaxis()

    # Second legend: Experiments (on the right)
    experiment_elements = [
        Patch(facecolor=colors[i], alpha=0.7, label=exp_id)
        for i, exp_id in enumerate(exp_ids)
    ]

    # Create legends at figure level (not axes level) for better control
    # This places them in figure coordinates, making them easier to include in saved output
    # Use 'upper center' alignment so legends are centered horizontally at their anchor points

    # First legend: Markers (left third of figure)
    fig.legend(
        handles=marker_elements,
        title="Markers",
        loc="upper center",
        bbox_to_anchor=(0.33, 0.08),
        fontsize=9,
        ncol=1,
    )

    # Second legend: Experiments (right two-thirds of figure)
    fig.legend(
        handles=experiment_elements,
        title="Experiment",
        loc="upper center",
        bbox_to_anchor=(0.67, 0.08),
        fontsize=9,
        ncol=1,
    )

    # Adjust layout to prevent overlap with legends
    plt.tight_layout(rect=[0, 0.14, 1, 1])  # Leave 14% space at bottom for legends

    # Save figure with tight bounding box to include everything
    plot_path = output_dir / "per_class_f1_boxplot.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.success(f"Saved per-class F1 boxplot: {plot_path}")


def plot_test_per_class_f1(all_metrics, output_dir):
    """Create scatter plot showing test per-class F1 scores (single values per class) from independent test dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter experiments that have test per-class metrics
    experiments_with_test = [
        m for m in all_metrics if "test_per_class" in m and m["test_per_class"]
    ]

    if not experiments_with_test:
        logger.warning(
            "No experiments with test per-class metrics found. Skipping test per-class plot."
        )
        return

    # Get all class names from the first experiment
    first_test_data = experiments_with_test[0]["test_per_class"]
    class_names = sorted(first_test_data.keys())

    if not class_names:
        logger.warning("No class names found in test per-class metrics.")
        return

    # Prepare data
    exp_ids = [m["experiment_id"] for m in experiments_with_test]
    n_experiments = len(exp_ids)
    n_classes = len(class_names)

    # Create figure with horizontal orientation
    fig, ax = plt.subplots(figsize=(14, max(10, n_classes * 0.8)))

    # Colors and markers for different experiments
    colors = plt.cm.Set3(range(n_experiments))
    markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h", "H", "+", "x"]

    # Position for each class on y-axis
    y_positions = np.arange(n_classes)
    marker_offset = 0.15 / n_experiments  # Vertical offset between experiments

    # Plot scatter points for each experiment
    for exp_idx, (m, exp_id) in enumerate(zip(experiments_with_test, exp_ids)):
        test_data = m["test_per_class"]

        f1_scores = []
        valid_y_positions = []

        for class_idx, class_name in enumerate(class_names):
            if class_name in test_data and "f1" in test_data[class_name]:
                f1_scores.append(test_data[class_name]["f1"])
                # Offset position based on experiment index
                offset = (exp_idx - n_experiments / 2 + 0.5) * marker_offset
                valid_y_positions.append(y_positions[class_idx] + offset)

        # Plot scatter points
        ax.scatter(
            f1_scores,
            valid_y_positions,
            color=colors[exp_idx],
            marker=markers[exp_idx % len(markers)],
            s=150,
            alpha=0.8,
            label=exp_id,
            edgecolors="black",
            linewidths=1.5,
            zorder=10,
        )

    # Customize plot
    ax.set_yticks(y_positions)
    ax.set_yticklabels(class_names, fontsize=9)

    # Add dotted lines separating each class
    for i in range(1, n_classes):
        ax.axhline(
            y=y_positions[i] - 0.5,
            color="black",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8,
        )

    ax.set_xlabel("F1 Score", fontsize=12)
    ax.set_ylabel("Class", fontsize=12)
    ax.set_title(
        "Test Per-Class F1 Scores\n(Independent Test Dataset from test_results/)",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.set_xlim(0, 1.0)

    # Add legend for experiments
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker=markers[i % len(markers)],
            color="w",
            markerfacecolor=colors[i],
            markersize=10,
            alpha=0.8,
            markeredgecolor="black",
            markeredgewidth=1.5,
            linestyle="",
            label=exp_id,
        )
        for i, exp_id in enumerate(exp_ids)
    ]

    ax.legend(
        handles=legend_elements,
        title="Experiment",
        bbox_to_anchor=(1.02, 0.5),
        loc="center left",
        fontsize=9,
    )

    # Invert y-axis so first class is at the top
    ax.invert_yaxis()

    plt.tight_layout()

    # Save figure
    plot_path = output_dir / "test_per_class_f1_scatter.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.success(f"Saved test per-class F1 scatter plot: {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare experiment results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "experiment_ids",
        nargs="*",
        help="Specific experiment IDs to compare (default: compare all completed)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for comparison results (default: auto-generated timestamped folder)",
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=DEFAULT_MIN_SUPPORT,
        help=f"Minimum samples per class per fold for reliable metrics (default: {DEFAULT_MIN_SUPPORT})",
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Compare only experiments in this group",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help=f"Path to experiments config file (default: {DEFAULT_EXPERIMENTS_FILE.name})",
    )

    args = parser.parse_args()

    # Resolve config file path
    if args.config:
        experiments_file = Path(args.config)
        if not experiments_file.is_absolute():
            # If relative path, resolve relative to configs directory
            experiments_file = SCRIPT_DIR / "configs" / experiments_file
    else:
        experiments_file = DEFAULT_EXPERIMENTS_FILE

    logger.info(f"Using experiments config: {experiments_file}")

    # Load experiments
    experiments = load_experiments(experiments_file)

    # Determine which experiments to compare
    if args.experiment_ids:
        exp_ids_to_compare = args.experiment_ids
        # Validate
        invalid_ids = [
            exp_id for exp_id in exp_ids_to_compare if exp_id not in experiments
        ]
        if invalid_ids:
            logger.error(f"Invalid experiment IDs: {', '.join(invalid_ids)}")
            sys.exit(1)
    else:
        # Compare all completed experiments (both build and train completed)
        # Optionally filter by group
        exp_ids_to_compare = [
            exp_id
            for exp_id, exp_data in experiments.items()
            if (
                exp_data.get("build_status") == "completed"
                and exp_data.get("train_status") == "completed"
                and (args.group is None or exp_data.get("group") == args.group)
            )
        ]

    if not exp_ids_to_compare:
        logger.warning("No experiments to compare.")
        sys.exit(0)

    # Create output directory with smart naming
    if args.output_dir:
        output_dir = args.output_dir
    else:
        # Generate folder name: group + experiment count + timestamp (timestamp at end for better sorting)
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        n_exp = len(exp_ids_to_compare)
        exp_label = "experiment" if n_exp == 1 else "experiments"

        if args.group:
            folder_name = f"{args.group}_{n_exp}_{exp_label}_{timestamp}"
        else:
            folder_name = f"{n_exp}_{exp_label}_{timestamp}"

        output_dir = OUTPUT_DIR_BASE / folder_name

    logger.info(
        f"Comparing {len(exp_ids_to_compare)} experiment(s): {', '.join(exp_ids_to_compare)}"
    )
    logger.info(
        f"Using minimum support threshold: {args.min_support} samples per class per fold"
    )
    logger.info(f"Output directory: {output_dir}")

    # Extract metrics from all experiments
    all_metrics = []
    for exp_id in exp_ids_to_compare:
        exp_data = experiments[exp_id]
        logger.info(f"Extracting metrics from {exp_id}...")
        metrics = extract_experiment_metrics(
            exp_id, exp_data, min_support=args.min_support
        )
        if metrics:
            all_metrics.append(metrics)
        else:
            logger.warning(f"Could not extract metrics from {exp_id}")

    if not all_metrics:
        logger.error("No metrics extracted from any experiment.")
        sys.exit(1)

    # Create comparison table
    logger.info("Creating comparison table...")
    comparison_df, all_test_datasets = create_comparison_table(all_metrics)
    save_comparison_table(comparison_df, all_test_datasets, output_dir)

    # Print to console (use display-friendly format with ± notation)
    df_console = comparison_df.copy()
    df_console["CV Balanced Acc"] = df_console.apply(
        lambda row: f"{row['cv_balanced_acc_mean']:.4f} ± {row['cv_balanced_acc_std']:.4f}",
        axis=1,
    )
    df_console["CV F1"] = df_console.apply(
        lambda row: f"{row['cv_f1_macro_mean']:.4f} ± {row['cv_f1_macro_std']:.4f}",
        axis=1,
    )
    df_console["Holdout Bal Acc"] = df_console["cv_holdout_test_balanced_acc"].apply(
        lambda x: f"{x:.4f}"
    )
    df_console["Holdout F1"] = df_console["cv_holdout_test_f1"].apply(
        lambda x: f"{x:.4f}"
    )

    # Add test dataset columns dynamically
    for dataset_name in all_test_datasets:
        df_console[f"Test {dataset_name} Bal Acc"] = df_console[f"test_{dataset_name}_balanced_acc"].apply(
            lambda x: f"{x:.4f}"
        )
        df_console[f"Test {dataset_name} F1"] = df_console[f"test_{dataset_name}_f1"].apply(
            lambda x: f"{x:.4f}"
        )

    # Select columns for console display
    display_cols = [
        "experiment_id",
        "description",
        "date_run",
        "CV Balanced Acc",
        "CV F1",
        "Holdout Bal Acc",
        "Holdout F1",
    ]

    # Add test dataset columns
    for dataset_name in all_test_datasets:
        display_cols.append(f"Test {dataset_name} Bal Acc")
        display_cols.append(f"Test {dataset_name} F1")

    df_console = df_console[display_cols]

    print("\n" + "=" * 120)
    print("EXPERIMENT COMPARISON")
    print("=" * 120)
    print(df_console.to_string(index=False))
    print("=" * 120 + "\n")

    # Generate plots
    if not args.no_plots:
        logger.info("Generating plots...")
        plot_cv_boxplots(all_metrics, output_dir)
        plot_per_class_comparison(all_metrics, output_dir, min_support=args.min_support)
        # Note: plot_test_per_class_f1 is no longer needed as test data is now integrated into plot_per_class_comparison

    logger.success(f"Comparison complete! Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
