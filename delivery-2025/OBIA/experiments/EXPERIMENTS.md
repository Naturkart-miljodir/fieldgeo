# Experiment Management System

This document describes the experiment management system for running and
comparing sensitivity analysis experiments in the fjellkartlegging project.

## Overview

The experiment management system consists of three main components:

1. **`experiments.yaml`** - Registry of all experiments with configurations
2. **`run_experiments.py`** - Script to run experiments systematically
3. **`compare_experiments.py`** - Script to compare results and visualizations

## Quick Start

### 1. Define a New Experiment

Add your experiment to `experiments.yaml`:

```yaml
experiments:
  my_experiment_name:
    group: input_data_2025q4
    config_file: configs/my_config.yaml
    test_aoi_path: path/to/test_aoi.gpkg
    splits_aoi_path: path/to/cv_splits.gpkg
    description: Brief description of what this experiment tests
    build_status: pending
    train_status: pending
    date_run: null
    notes: Additional notes about the experiment
```

**Key fields:**

- `group`: Experiment group name for organizing related experiments
  (e.g., "input_data_2025q4", "feature_ablation_2025q4")
- `config_file`: Path to your YAML config file for the build step
  (relative to project root)
- `test_aoi_path`: Path to test AOI file for model evaluation
- `splits_aoi_path`: Path to CV splits AOI file for cross-validation
- `description`: Short description of the experiment
- `build_status`: Status of segment building - `pending` or `completed`
  (automatically updated)
- `train_status`: Status of model training - `pending` or `completed`
  (automatically updated)
- `date_run`: Date when experiment was fully completed
  (automatically updated)
- `notes`: Optional notes for reference

### 2. Run Experiments

```bash
# List all experiment groups
uv run python experiments/run_experiments.py --list-groups

# List all experiments
uv run python experiments/run_experiments.py --list

# List experiments in a specific group
uv run python experiments/run_experiments.py --list --group input_data_2025q4

# Run all pending experiments
uv run python experiments/run_experiments.py --all

# Run all pending experiments in a group
uv run python experiments/run_experiments.py --all --group input_data_2025q4

# Run specific experiments
uv run python experiments/run_experiments.py rgb_twi_dtm_projectdata rgb_dtm_no_twi
```

The runner will:

1. Build segments using the config file
2. Train the model with cross-validation
3. Generate evaluation metrics
4. Update experiment status to `completed`

### 3. Compare Results

```bash
# Compare all completed experiments
uv run python experiments/compare_experiments.py

# Compare all completed experiments in a group
uv run python experiments/compare_experiments.py --group input_data_2025q4

# Compare specific experiments
uv run python experiments/compare_experiments.py rgb_twi_dtm_projectdata rgb_dtm_no_twi

# Skip plot generation (faster)
uv run python experiments/compare_experiments.py --no-plots
```

Outputs are saved to `results/comparisons/`:

- `experiments_comparison.csv` - Metrics table in CSV format
- `experiments_comparison.md` - Metrics table in markdown format
- `cv_boxplot_comparison.png` - Boxplot of CV fold scores
- `per_class_f1_comparison.png` - Per-class F1 score comparison

## Directory Structure

```
fjellkartlegging/
├── experiments.yaml                 # Experiment registry
├── run_experiments.py               # Experiment runner
├── compare_experiments.py           # Results comparison script
├── configs/                         # Configuration files
│   ├── config_1.yaml
│   ├── config_2.yaml
│   └── ...
└── results/                         # Experiment results
    ├── experiment_1/
    │   ├── segments.gpkg
    │   └── model_eval/
    │       ├── cv_summary.txt
    │       ├── cv_per_class_statistics.csv
    │       ├── cv_per_fold_metrics.csv
    │       ├── classification_report.txt
    │       ├── confusion_matrix.csv
    │       ├── confusion_matrix.png
    │       ├── feature_importance.png
    │       └── *_segmentation_model.pkl
    ├── experiment_2/
    │   └── ...
    └── comparisons/                 # Generated comparison outputs
        ├── experiments_comparison.csv
        ├── experiments_comparison.md
        ├── cv_boxplot_comparison.png
        └── per_class_f1_comparison.png
```

## Workflow for Sensitivity Analysis

### Typical Workflow

1. **Design experiments**: Identify which input data combinations to test
2. **Create configs**: Create a YAML config file for each experiment
3. **Register experiments**: Add each experiment to `experiments.yaml`
4. **Run experiments**: Use `run_experiments.py` to execute them
5. **Compare results**: Use `compare_experiments.py` to analyze differences
6. **Iterate**: Based on results, design follow-up experiments

### Example: Testing Feature Combinations

```yaml
experiments:
  # Baseline - all features
  baseline_rgb_twi_dtm:
    group: feature_ablation_2025q4
    config_file: configs/baseline_rgb_twi_dtm.yaml
    test_aoi_path: /path/to/test_aoi.gpkg
    splits_aoi_path: /path/to/cv_splits.gpkg
    description: Baseline with all features (RGB+TWI+DTM)
    build_status: pending
    train_status: pending
    date_run: null
    notes: Full feature set

  # Ablation - remove TWI
  ablation_no_twi:
    group: feature_ablation_2025q4
    config_file: configs/ablation_rgb_dtm.yaml
    test_aoi_path: /path/to/test_aoi.gpkg
    splits_aoi_path: /path/to/cv_splits.gpkg
    description: RGB+DTM only (no TWI)
    build_status: pending
    train_status: pending
    date_run: null
    notes: Test importance of TWI

  # Ablation - remove DTM
  ablation_no_dtm:
    group: feature_ablation_2025q4
    config_file: configs/ablation_rgb_twi.yaml
    test_aoi_path: /path/to/test_aoi.gpkg
    splits_aoi_path: /path/to/cv_splits.gpkg
    description: RGB+TWI only (no DTM)
    build_status: pending
    train_status: pending
    date_run: null
    notes: Test importance of DTM

  # Minimal - RGB only
  minimal_rgb_only:
    group: feature_ablation_2025q4
    config_file: configs/minimal_rgb.yaml
    test_aoi_path: /path/to/test_aoi.gpkg
    splits_aoi_path: /path/to/cv_splits.gpkg
    description: RGB only
    build_status: pending
    train_status: pending
    date_run: null
    notes: Minimal feature set
```

Then run all experiments in the group:

```bash
# Run all pending in this group
uv run python experiments/run_experiments.py --all --group feature_ablation_2025q4

# Compare all completed in this group
uv run python experiments/compare_experiments.py --group feature_ablation_2025q4
```

## Metrics Extracted

The comparison script extracts and compares:

### Cross-Validation Metrics (from training)

- **CV Balanced Accuracy**: Mean ± std across folds
- **CV F1 Score (macro)**: Mean across classes
- **CV Precision (macro)**: Mean across classes
- **CV Recall (macro)**: Mean across classes
- **Per-fold scores**: Individual fold performances
- **Per-class statistics**: F1, precision, recall per class

### Test Set Metrics (from held-out test set)

- **Test F1 Score (macro)**
- **Test Precision (macro)**
- **Test Recall (macro)**
- **Test Support**: Number of test samples

## Visualizations

### 1. CV Boxplot Comparison

Shows distribution of cross-validation fold scores across experiments.
Helps identify:

- Which experiments have more stable performance (smaller variance)
- Which experiments perform best on average
- Outlier folds that may indicate issues

### 2. Per-Class F1 Comparison

Grouped bar chart showing F1 score for each class across experiments.
Helps identify:

- Which features help specific classes
- Classes that are consistently hard/easy to predict
- Feature combinations that improve specific classes

## Best Practices

### Naming Conventions

Use descriptive experiment IDs that indicate what's being tested:

- `rgb_twi_dtm_projectdata` - Features + data source
- `ablation_no_twi` - What was removed
- `sensitivity_reduced_samples` - What parameter changed

### Config File Organization

Keep config files organized:

```
configs/
├── baselines/
│   └── baseline_full.yaml
├── ablations/
│   ├── ablation_no_twi.yaml
│   └── ablation_no_dtm.yaml
└── sensitivity/
    ├── sensitivity_reduced_training.yaml
    └── sensitivity_different_splits.yaml
```

### Version Control

- Commit `experiments.yaml` after adding new experiments
- Commit config files along with experiment definitions
- Optionally commit comparison results for documentation
- Consider `.gitignore` for large result files (models, segments)

### Documentation

For each experiment, document in `notes`:

- Hypothesis being tested
- Key differences from baseline
- Any special considerations
- Links to related experiments

## Troubleshooting

### Experiment fails during build

- Check that config file path is correct
- Verify all data paths in config exist
- Check disk space for segments file

### Experiment fails during training

- Verify `test_aoi_path` and `splits_aoi_path` in experiments.yaml
- Check that segments were generated successfully
- Review memory usage (large segment files)

### Comparison script can't find metrics

- Ensure experiment status is `completed`
- Check that `model_eval/` directory exists
- Verify metric files were generated during training

### Missing fold scores in boxplot

- Check `cv_summary.txt` exists and is properly formatted
- Verify cross-validation was run during training
- Ensure per-fold metrics were saved

## Advanced Usage

### Custom Output Directory

```bash
uv run python compare_experiments.py -o results/custom_comparison
```

### Comparing Subset of Experiments

```bash
# Only compare experiments with "ablation" in the name
uv run python compare_experiments.py ablation_no_twi ablation_no_dtm
```

### Re-running Failed Experiments

The experiment runner uses two-stage status tracking (`build_status` and
`train_status`), which allows smart recovery from failures:

**If build completed but train failed:**

```yaml
experiments:
  my_experiment:
    build_status: completed  # Keep as completed
    train_status: pending    # Reset to pending
```

When you re-run, it will skip the build step and only run training!

**If build failed:**

```yaml
experiments:
  my_experiment:
    build_status: pending    # Reset to pending
    train_status: pending    # Also reset
```

**If you want to force a complete re-run:**

```yaml
experiments:
  my_experiment:
    build_status: pending    # Reset both
    train_status: pending
```

Then run again:

```bash
uv run python experiments/run_experiments.py my_experiment
```

## Integration with Git

### Recommended Git Workflow

1. Create experiment branch:

   ```bash
   git checkout -b experiments/sensitivity-analysis
   ```

2. Add experiment definitions:

   ```bash
   git add experiments.yaml configs/
   git commit -m "Add sensitivity analysis experiments"
   ```

3. Run experiments (results not committed):

   ```bash
   uv run python run_experiments.py --all
   ```

4. Generate and commit comparisons:

   ```bash
   uv run python compare_experiments.py
   git add experiments.yaml results/comparisons/
   git commit -m "Add sensitivity analysis results"
   ```

5. Merge to main when analysis is complete

## Tips for Collaborative Work

1. **Coordinate experiment IDs**: Use a naming convention to avoid conflicts
2. **Share configs early**: Commit config files before running experiments
3. **Document results**: Use the `notes` field liberally
4. **Compare incrementally**: Run comparisons as experiments complete
5. **Track in issues**: Reference experiment IDs in issue discussions

## Example: Complete Sensitivity Analysis

```bash
# 1. Set up experiments
cat experiments.yaml  # Review experiment definitions

# 2. Run all experiments
uv run python run_experiments.py --all

# 3. Generate comparison
uv run python compare_experiments.py

# 4. Review results
cat results/comparisons/experiments_comparison.md
open results/comparisons/cv_boxplot_comparison.png
open results/comparisons/per_class_f1_comparison.png

# 5. Document findings
git add experiments.yaml results/comparisons/
git commit -m "Complete sensitivity analysis: TWI improves performance by 5%"
```
