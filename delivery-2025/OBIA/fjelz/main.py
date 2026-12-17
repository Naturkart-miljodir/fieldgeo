from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import click
import geopandas as gpd
import joblib
from nested_lookup import nested_lookup
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm
import torch

import yaml

from .config_parser import get_dataloader, get_metrics
from .logging import log_metrics_to_tensorboard
from .export import export_raster, export_vector
from .features import get_features
from .predict import model_predict
from .segmentation import (
    clip_gdf_overlap,
    get_dominant_class,
    rasterize_predictions,
    segment_rgb,
    vectorize,
)
from .train import train_model
from .evaluation import evaluate_test_set
from .mappings import DEFAULT_CLASS_MAPPING
from .export import save_gpkg


@click.group()
def cli():
    pass


@cli.command("build")
@click.option(
    "-c",
    "--dataloader-config-path",
    default="configs/fjelz_config.yaml",
    help="Path to the dataloader config file (default: configs/fjelz_config.yaml).",
)
@click.option(
    "-o",
    "--output-dir",
    default="data",
    help="Path to save the segments file (default: data/segments.gpkg).",
)
@click.option(
    "-n",
    "--output-name",
    default=None,
    help="Custom output filename (optional, defaults to segments_train_ds.gpkg or segments_test.gpkg based on mode).",
)
@click.option(
    "-b",
    "--buffer-mask",
    default=0,
    type=int,
    help="Buffer mask for segmentation in pixels (default: 0).",
)
@click.option(
    "-m",
    "--dataloader-mode",
    default="train",
    help="Mode for dataloader (default: train).",
)
@click.option(
    "--key",
    "-k",
    multiple=True,
    help="Set a key in the YAML config file. Use 'path.to.key=value'.",
)
@click.option(
    "--feature-set",
    "-f",
    default="fjell",
    help="Feature set to use: 'fjell' or 'marine' (default: fjell).",
)
def build(
    dataloader_config_path,
    output_dir,
    output_name,
    buffer_mask,
    dataloader_mode,
    key,
    feature_set,
):
    # Load config to get remove_overlap from sampler
    with open(dataloader_config_path) as file:
        config = yaml.safe_load(file)

    # Get sampler config for the specified mode
    sampler_config = config[f"{dataloader_mode}_sampler"]["init_args"]
    shape = sampler_config["shape"][0]  # Assuming square windows
    stride = sampler_config["stride"][0]
    remove_overlap = (shape - stride) // 2
    logger.info(
        f"Calculated remove_overlap: {remove_overlap} pixels (shape={shape}, stride={stride})"
    )

    dataloader = get_dataloader(
        dataloader_config_path, mode=dataloader_mode, key_overrides=key
    )

    gdf_list = []

    # Wrap the dataloader with tqdm for progress tracking
    for batch in tqdm(dataloader, desc="Processing batches"):
        # Prepare batch items for parallel processing
        items = []
        windows = []
        for i, index in enumerate(batch["index"]):
            item = {k: v[i] for k, v in batch.items()}
            items.append(item)
            windows.append(dataloader.sampler.windows[index])

        # foo = build_item(items[0], windows[0], remove_overlap, buffer_mask)

        # Process batch items in parallel
        with Pool() as pool:
            process_func = partial(
                build_item,
                remove_overlap=remove_overlap,
                buffer_mask=buffer_mask,
                feature_set=feature_set,
            )
            results = pool.starmap(process_func, zip(items, windows))

        gdf_list.extend(results)

    # export to gpkg
    logger.info("Export to gpkg")
    gdf = gpd.GeoDataFrame(pd.concat(gdf_list))
    gdf.reset_index(drop=True, inplace=True)
    if output_name is None:
        output_path = Path(output_dir) / f"segments_{dataloader_mode}.gpkg"
    else:
        if not str(output_name).endswith(".gpkg"):
            output_name = str(output_name) + ".gpkg"
        output_path = Path(output_dir) / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_gpkg(gdf, output_path)
    logger.info(f"Segments saved to {output_path}")


def build_item(item, window, remove_overlap, buffer_mask=0, feature_set="fjell"):
    index = item["index"]
    logger.info(f"Processing item {index}")

    logger.info("Segmentation")
    segments = segment_rgb(item, buffer_mask=buffer_mask)

    logger.info("Vectorize segments")
    gdf = vectorize(segments, window)
    if gdf.empty:
        logger.warning(f"No valid segments found for window {window['index']}")
        return gdf

    logger.info("Get dominant class")
    dominant_class_df = get_dominant_class(segments, item["nin"].cpu().numpy())
    gdf = gdf.merge(dominant_class_df, on="segment_id", how="left")

    logger.info("Get features")
    features_df = get_features(segments, item, mode=feature_set)
    gdf = gdf.merge(features_df, on="segment_id", how="left")

    logger.info("Remove overlap")
    gdf = clip_gdf_overlap(gdf, window, remove_overlap)

    return gdf


@cli.command("train")
@click.option(
    "-s",
    "--segments-path",
    default="data/segments_train_ds.gpkg",
    help="Path to the segments file.",
)
@click.option(
    "-o",
    "--output-dir",
    default="data",
    help="Directory to save the trained model and evaluation results.",
)
@click.option(
    "-sp",
    "--splits-path",
    default=None,
    help="Path to pre-generated splits file (optional).",
)
def train(segments_path, output_dir, splits_path):
    # load data
    logger.info("Loading segments and test AOI")
    segments = gpd.read_file(segments_path)

    # load splits if provided
    splits = None
    if splits_path is not None:
        logger.info(f"Loading splits from {splits_path}")
        splits = gpd.read_file(splits_path)

    # train model
    logger.info("Train model")
    rf_model = train_model(
        segments=segments,
        output_dir=Path(output_dir),
        splits=splits,
    )

    # save model with datetime prefix
    logger.info("Save model")
    current_time = datetime.now().strftime("%Y%m%d%H%M%S")
    output_path = Path(output_dir) / f"{current_time}_segmentation_model.pkl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, output_path)
    logger.info(f"Model saved as {output_path}")


@cli.command("predict")
@click.option(
    "-c",
    "--dataloader-config-path",
    default="configs/fjelz_config.yaml",
    help="Path to the dataloader config file.",
)
@click.option(
    "-m",
    "--model-path",
    default="data/segmentation_model.pkl",
    help="Path to the trained model file.",
)
@click.option(
    "-o",
    "--output-dir",
    default="data",
    help="Path to save the predictions.",
)
@click.option(
    "-b",
    "--buffer-mask",
    default=0,
    type=int,
    help="Buffer mask for segmentation in pixels (default: 0).",
)
@click.option(
    "--feature-set",
    "-f",
    default="fjell",
    help="Feature set to use: 'fjell' or 'marine' (default: fjell).",
)
def predict(dataloader_config_path, model_path, output_dir, buffer_mask, feature_set):
    # Load config to get remove_overlap from pred_sampler
    with open(dataloader_config_path) as file:
        config = yaml.safe_load(file)

    sampler_config = config["pred_sampler"]["init_args"]
    shape = sampler_config["shape"][0]  # Assuming square windows
    stride = sampler_config["stride"][0]
    remove_overlap = (shape - stride) // 2
    logger.info(
        f"Calculated remove_overlap: {remove_overlap} pixels (shape={shape}, stride={stride})"
    )
    dataloader = get_dataloader(dataloader_config_path, mode="pred")
    model = joblib.load(model_path)

    # initialization
    model_id = Path(model_path).stem.split("_")[0]
    aoi_id = Path(sampler_config["aoi_path"]).stem

    # Process batches
    for batch in tqdm(dataloader, desc="Processing batches"):
        # Prepare batch items for parallel processing
        items = []
        windows = []
        for i, index in enumerate(batch["index"]):
            item = {k: v[i] for k, v in batch.items()}
            items.append(item)
            windows.append(dataloader.sampler.windows[index])

        with Pool() as pool:
            process_func = partial(
                predict_item,
                model=model,
                remove_overlap=remove_overlap,
                buffer_mask=buffer_mask,
                feature_set=feature_set,
            )
            batch_results = pool.starmap(process_func, zip(items, windows))

        # Export all results at once after processing is complete
        logger.info("Exporting")
        for item, gdf in zip(items, batch_results):
            if gdf.empty:
                logger.warning(f"Empty gdf for item {item['index']}")
                continue

            output_path_raster = Path(output_dir) / f"{model_id}_{aoi_id}_preds.tif"
            export_raster(gdf, output_path_raster, dataloader.sampler.aoi)
            output_path_vector = Path(output_dir) / f"{model_id}_{aoi_id}_preds.gpkg"
            export_vector(gdf, output_path_vector)


def predict_item(
    item, window, model, remove_overlap, buffer_mask=0, feature_set="fjell"
):
    logger.info(f"Processing item {item['index']}")

    logger.info("Segmentation")
    segments = segment_rgb(item, buffer_mask=buffer_mask)

    logger.info("Vectorize segments")
    gdf = vectorize(segments, window)

    logger.info("Get features")
    features_df = get_features(segments, item, mode=feature_set)

    logger.info("Predict")
    features_df = model_predict(model, features_df)
    gdf = gdf.merge(features_df, on="segment_id", how="left")

    logger.info("Remove overlap")
    gdf = clip_gdf_overlap(gdf, window, remove_overlap)

    return gdf


@cli.command("segment")
@click.option(
    "-c",
    "--dataloader-config-path",
    default="configs/segment_config.yaml",
    help="Path to the dataloader config file.",
)
@click.option(
    "-o",
    "--output-dir",
    default="data",
    help="Base path for output files (without extension).",
)
@click.option(
    "-b",
    "--buffer-mask",
    default=0,
    type=int,
    help="Buffer mask for segmentation in pixels (default: 0).",
)
def segment(dataloader_config_path, output_dir, buffer_mask):
    """Perform segmentation and export results to raster and vector formats."""
    # Load config to get remove_overlap from pred_sampler
    with open(dataloader_config_path) as file:
        config = yaml.safe_load(file)

    sampler_config = config["pred_sampler"]["init_args"]
    shape = sampler_config["shape"][0]  # Assuming square windows
    stride = sampler_config["stride"][0]
    remove_overlap = (shape - stride) // 2
    logger.info(
        f"Calculated remove_overlap: {remove_overlap} pixels (shape={shape}, stride={stride})"
    )

    dataloader = get_dataloader(dataloader_config_path, mode="pred")

    # Process batches
    for batch in tqdm(dataloader, desc="Processing batches"):
        # Prepare batch items for parallel processing
        items = []
        windows = []
        for i, index in enumerate(batch["index"]):
            item = {k: v[i] for k, v in batch.items()}
            items.append(item)
            windows.append(dataloader.sampler.windows[index])

        ## temp without multiprocessing
        # batch_results = [segment_item(item, window, remove_overlap) for item, window in zip(items, windows)]

        # Process batch items in parallel
        with Pool() as pool:
            process_func = partial(
                segment_item,
                remove_overlap=remove_overlap,
                buffer_mask=buffer_mask,
            )
            batch_results = pool.starmap(process_func, zip(items, windows))

        # Export results
        logger.info("Exporting")
        for item, gdf in zip(items, batch_results):
            if gdf.empty:
                logger.warning(f"Empty gdf for item {item['index']}")
                continue

            output_path = Path(output_dir) / "segments.gpkg"
            export_vector(gdf, output_path, dissolve=False)


def segment_item(item, window, remove_overlap, buffer_mask=0):
    logger.info(f"Processing item {item['index']}")

    logger.info("Segmentation")
    segments = segment_rgb(item, buffer_mask=buffer_mask)

    logger.info("Vectorize segments")
    gdf = vectorize(segments, window)
    if gdf.empty:
        logger.warning(f"No valid segments found for window {window['index']}")
        return gdf

    logger.info("Remove overlap")
    gdf = clip_gdf_overlap(gdf, window, remove_overlap)

    return gdf


@cli.command("test_pix")
@click.option(
    "-c",
    "--dataloader-config-path",
    default="configs/fjelz_config.yaml",
    help="Path to the dataloader config file.",
)
@click.option(
    "-m",
    "--model-path",
    required=True,
    help="Path to the trained model file.",
)
@click.option(
    "-o",
    "--output-dir",
    default="data/test_results",
    help="Directory to save test results.",
)
@click.option(
    "-b",
    "--buffer-mask",
    default=0,
    type=int,
    help="Buffer mask for segmentation in pixels (default: 0).",
)
@click.option(
    "--feature-set",
    "-f",
    default="fjell",
    help="Feature set to use: 'fjell' or 'marine' (default: fjell).",
)
def test_pix(dataloader_config_path, model_path, output_dir, buffer_mask, feature_set):
    """Test model performance using test dataset from config."""
    # Load config to get remove_overlap from test_sampler
    with open(dataloader_config_path) as file:
        config = yaml.safe_load(file)

    sampler_config = config["test_sampler"]["init_args"]
    shape = sampler_config["shape"][0]  # Assuming square windows
    stride = sampler_config["stride"][0]
    remove_overlap = (shape - stride) // 2
    class_names = nested_lookup("classes", config["test_dataset"])
    logger.info(
        f"Calculated remove_overlap: {remove_overlap} pixels (shape={shape}, stride={stride})"
    )

    # Load model
    logger.info("Loading model")
    model = joblib.load(model_path)

    # Set n_jobs=1 on all estimators in the pipeline to prevent nested parallelism
    # This is critical when using multiprocessing at the batch level
    if hasattr(model, "steps"):
        # It's a pipeline
        for name, estimator in model.steps:
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1

    # Get dataloader with test dataset
    dataloader = get_dataloader(dataloader_config_path, mode="test")

    # Get metrics
    test_metrics = get_metrics(dataloader_config_path, mode="test")
    logger.info(f"Loaded {len(test_metrics)} test metrics")

    # Process batches
    for batch in tqdm(dataloader, desc="Processing test batches"):
        # Prepare batch items for parallel processing
        items = []
        windows = []
        for i, index in enumerate(batch["index"]):
            # Extract only the data, not references to dataset
            item = {
                k: (v[i].clone().detach() if isinstance(v[i], torch.Tensor) else v[i])
                for k, v in batch.items()
            }
            items.append(item)
            windows.append(dataloader.sampler.windows[index])

        # Process batch items in parallel using test_pix_item
        with Pool() as pool:
            process_func = partial(
                test_pix_item,
                model=model,
                remove_overlap=remove_overlap,
                buffer_mask=buffer_mask,
                feature_set=feature_set,
            )
            nin_preds = pool.starmap(process_func, zip(items, windows))

        # Remove raster overlap
        logger.info("Rebatching and removing overlap raster")
        batch["nin_pred"] = torch.from_numpy(np.stack(nin_preds))

        if remove_overlap > 0:
            for key in batch:
                if batch[key].ndim == 4:
                    batch[key] = batch[key][
                        :,
                        :,
                        remove_overlap:-remove_overlap,
                        remove_overlap:-remove_overlap,
                    ]

        # Update metrics with the batched tensors
        logger.info("Updating metrics")
        for metric in test_metrics.values():
            metric.update(batch)

    # Compute final metrics
    logger.info("Computing final metrics")
    results = {}
    for name, metric in test_metrics.items():
        results[name] = metric.compute()
        logger.info(f"{name}: {results[name]}")

    # Log to TensorBoard
    log_metrics_to_tensorboard(results, output_dir, class_names)


def test_pix_item(
    item, window, model, remove_overlap, buffer_mask=0, feature_set="fjell"
):
    """Process a single test item and add nin_pred."""
    logger.info(f"Processing test item {item['index']}")

    logger.info("Segmentation")
    segments = segment_rgb(item, buffer_mask=buffer_mask)

    logger.info("Vectorize segments")
    gdf = vectorize(segments, window)

    if gdf.empty:
        logger.warning(f"No valid segments found for window {window['index']}")
        num_classes = item["nin"].shape[0]
        H, W = item["rgb"].shape[1:3]
        nin_pred = np.zeros((num_classes, H, W), dtype=np.float32)
        return gdf, nin_pred

    logger.info("Get dominant class")
    dominant_class_df = get_dominant_class(segments, item["nin"].cpu().numpy())
    gdf = gdf.merge(dominant_class_df, on="segment_id", how="left")

    logger.info("Get features")
    features_df = get_features(segments, item, mode=feature_set)
    gdf = gdf.merge(features_df, on="segment_id", how="left")

    logger.info("Predict")
    feature_cols = [
        col
        for col in gdf.columns
        if col not in ["segment_id", "geometry", "dominant_class", "pred"]
    ]
    X = gdf[feature_cols].values
    y_prob = model.predict_proba(X)
    gdf["pred"] = np.argmax(y_prob, axis=1) + 1

    logger.info("Clip overlap")
    gdf = clip_gdf_overlap(gdf, window, remove_overlap)

    logger.info("Rasterize predictions")
    segments_df = gdf[["segment_id"]].copy()
    nin_pred = rasterize_predictions(y_prob, segments, segments_df)

    return nin_pred


@cli.command("test")
@click.option(
    "-m",
    "--model-path",
    required=True,
    help="Path to the trained model file.",
)
@click.option(
    "-s",
    "--segments-path",
    required=True,
    help="Path to segments geopackage file.",
)
@click.option(
    "-t",
    "--test-set-path",
    required=True,
    help="Path to test set geopackage with ground truth polygons.",
)
@click.option(
    "-o",
    "--output-dir",
    default="data/test_results",
    help="Directory to save test results.",
)
def test(model_path, segments_path, test_set_path, output_dir):
    """Test model performance at segment level using spatial join with test set."""
    # Load model
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)

    # Load segments
    logger.info(f"Loading segments from {segments_path}")
    segments_gdf = gpd.read_file(segments_path)
    logger.info(f"Loaded {len(segments_gdf)} segments")

    # Load test set
    logger.info(f"Loading test set from {test_set_path}")
    test_gdf = gpd.read_file(test_set_path)
    logger.info(f"Loaded {len(test_gdf)} test polygons")

    # Run model prediction on segments
    feature_cols = [
        col
        for col in segments_gdf.columns
        if col not in ["segment_id", "geometry", "dominant_class", "pred"]
    ]
    logger.info("Running model predictions on segments")
    X = segments_gdf[feature_cols].values
    y_pred = model.predict(X)
    segments_gdf["pred"] = y_pred

    # Spatial join: find dominant prediction for each test polygon
    if segments_gdf.crs != test_gdf.crs:
        logger.info(f"Reprojecting test set from {test_gdf.crs} to {segments_gdf.crs}")
        test_gdf = test_gdf.to_crs(segments_gdf.crs)
    logger.info("Performing spatial join to get predictions for test polygons")
    joined = gpd.sjoin(
        segments_gdf[["geometry", "pred"]],
        test_gdf,
        how="inner",
        predicate="intersects",
    )

    # Calculate intersection areas for area-based weighting
    logger.info("Computing intersection areas for area-based weighting")
    joined["intersection_area"] = joined.geometry.area

    # Get dominant prediction based on area-weighted voting
    def get_area_weighted_prediction(group):
        """Get prediction class with largest total intersection area."""
        area_by_pred = group.groupby("pred")["intersection_area"].sum()
        return area_by_pred.idxmax() if len(area_by_pred) > 0 else 0

    dominant_preds = joined.groupby("index_right").apply(get_area_weighted_prediction)
    test_gdf["dominant_pred"] = test_gdf.index.map(dominant_preds).fillna(0).astype(int)
    test_gdf = test_gdf[test_gdf.dominant_pred != 0]

    # Get dominant_true using argmax along class columns
    class_names = [
        DEFAULT_CLASS_MAPPING[cls] for cls in model.classes_
    ]  # e.g., ["NA-F", "NA-IA01", ...]

    # Add missing classes
    missing_classes = set(class_names) - set(test_gdf.columns)
    if missing_classes:
        logger.warning(f"Missing classes: {missing_classes}, adding dummy cols ")
        for cls_name in missing_classes:
            test_gdf[cls_name] = 0

    # Filter out polygons not part of the class system
    initial_count = len(test_gdf)
    test_gdf = test_gdf[test_gdf[class_names].values.sum(axis=1) != 0]  # filter
    filtered_count = initial_count - len(test_gdf)
    if filtered_count > 0:
        logger.warning(
            f"Filtered out {filtered_count}/{initial_count} test polygons that have no labels for model classes"
        )

    # Dominant class per test poly
    test_gdf["dominant_true"] = np.argmax(test_gdf[class_names].values, axis=1) + 1

    # Evaluate and save results
    results = evaluate_test_set(
        y_true=test_gdf["dominant_true"].values,  # Not needed since we have predictions
        y_pred=test_gdf["dominant_pred"].values,  # Pass precomputed predictions
        class_names=class_names,
        outdir=output_dir,
    )

    # Save the test GDF with predictions
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "test_predictions.gpkg"
    save_gpkg(test_gdf, output_path)

    logger.success("Segment-level test completed successfully!")
    return results


if __name__ == "__main__":
    cli()
