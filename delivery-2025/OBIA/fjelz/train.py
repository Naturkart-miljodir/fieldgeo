from pathlib import Path

import geopandas as gpd
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit

from fjelz.evaluation import (
    evaluate_cv_performance_detailed,
    evaluate_test_set,
    plot_feature_importance,
)
from fjelz.export import save_gpkg
from fjelz.mappings import DEFAULT_CLASS_MAPPING
from fjelz.splits import load_norway_aoi, make_splits, split_data


def print_class_distribution(split_id, y_train, y_test):
    """Print class distribution across splits and test set."""
    logger.info("Class distribution per split:")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)

    train_crosstab = pd.crosstab(split_id, y_train, margins=True)
    logger.info(f"\n{train_crosstab}")

    test_dist = pd.Series(y_test).value_counts().sort_index()
    test_row = pd.DataFrame([test_dist.values], columns=test_dist.index, index=["Test"])
    test_row["All"] = test_row.sum(axis=1)
    logger.info(f"\n{test_row}")


def train_model(
    segments: gpd.GeoDataFrame,
    output_dir: Path,
    max_per_class: int = 10000,
    splits: gpd.GeoDataFrame | None = None,
) -> RandomForestClassifier:
    # Filter to maximum n_max samples per class
    segments = segments.groupby("dominant_class", group_keys=False).apply(
        lambda x: x.sample(n=min(len(x), max_per_class), random_state=42)
    )

    # Make splits
    if splits is None:
        n_splits = 10
        norway = load_norway_aoi(segments.crs)
        splits = make_splits(aoi=norway, grid_size=10000, n_splits=n_splits)
    else:
        n_splits = splits.split_id.max() + 1

    segments = split_data(segments, splits)
    segments_train = segments[segments.split_id != n_splits - 1]
    segments_test = segments[segments.split_id == n_splits - 1]

    # Export splits
    save_gpkg(splits, output_dir / "splits.gpkg")
    save_gpkg(segments_train, output_dir / "segments_train.gpkg")
    save_gpkg(segments_test, output_dir / "segments_test_from_train_ds.gpkg")
    save_gpkg(segments, output_dir / "segments_splitted.gpkg")

    # Make np arrays
    feature_cols = [
        col
        for col in segments.columns
        if col
        not in ["segment_id", "geometry", "dominant_class", "tile_id", "split_id"]
    ]
    X_train = segments_train[feature_cols].values
    y_train = segments_train["dominant_class"].values
    split_id = segments_train.split_id.values
    X_test = segments_test[feature_cols].values
    y_test = segments_test["dominant_class"].values

    # Print class distribution
    print_class_distribution(split_id, y_train, y_test)

    # Create base RandomForest model
    base_rf = RandomForestClassifier(
        bootstrap=True,
        class_weight="balanced",
        n_jobs=-2,
        random_state=41,
    )

    # Define custom search grid
    param_grid = {
        "n_estimators": [300],
        "criterion": ["gini"],
        "min_samples_split": [10],
        "min_samples_leaf": [20],
        "max_features": ["sqrt"],
        "max_depth": [20],
    }

    # GridSearchCV with PredefinedSplit
    cv_splitter = PredefinedSplit(split_id)
    logger.info("Tuning RandomForest with GridSearchCV")
    grid_search = GridSearchCV(
        base_rf,
        param_grid,
        cv=cv_splitter,
        scoring="balanced_accuracy",
        n_jobs=-1,
        verbose=2,
    )

    # Fit and get best model
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_

    logger.info(f"Best parameters: {grid_search.best_params_}")
    logger.info(f"Best CV score: {grid_search.best_score_:.3f}")

    # CV evaluation with detailed per-class metrics
    logger.info("Starting cross-validation evaluation...")
    evaluate_cv_performance_detailed(
        model=model,
        X_train=X_train,
        y_train=y_train,
        cv_splitter=cv_splitter,
        class_mapping=DEFAULT_CLASS_MAPPING,
        outdir=output_dir,
    )

    # Plot feature importance
    logger.info("Feature importance")
    plot_feature_importance(
        model, feature_cols, outdir=output_dir, filename="feature_importance.png"
    )

    # Test set evaluation
    logger.info("Starting test set evaluation...")
    y_pred = model.predict(X_test)
    class_names = [DEFAULT_CLASS_MAPPING[cls] for cls in model.classes_]
    evaluate_test_set(
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        outdir=output_dir,
    )

    return model
