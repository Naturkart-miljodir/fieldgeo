
import click
import fiftyone as fo
from pathlib import Path
import geopandas as gpd
from loguru import logger

from fiftyone_tools.preprocessing_polygon import process_dataset_polygon_centric
from fiftyone_tools.preprocessing_image_classification import process_tiles_for_classification
from fiftyone_tools.raster_predictions import process_predictions_from_raster
from fiftyone_tools.loader import visualize as visualize_dataset
from fiftyone_tools.config import load_config
from fiftyone_tools.extraction import run_extraction
from fiftyone_tools.export import export_view_to_geopackage
from fiftyone_tools.mapping import load_class_mapping_from_csv

@click.group()
def cli():
    """FiftyOne Data Preparation and Visualization Tool."""
    pass

@cli.command()
@click.option("--config", type=click.Path(exists=True), help="Path to YAML config file")
@click.option("--rgb", help="Path to RGB mosaic GeoTIFF")
@click.option("--ae", help="Path to AlphaEarth Embeddings GeoTIFF")
@click.option("--labels", help="Path to Labels GeoPackage")
@click.option("--output", help="Output directory")
@click.option("--padding", default=None, type=float, help="Context padding in meters (default: 100)")
@click.option("--data-dir-name", default=None, help="Name of the output data directory (default: data)")
@click.option("--labels-dir-name", default=None, help="Name of the output labels directory (default: labels)")
@click.option("--max-samples", default=None, type=int, help="Maximum number of polygons to process (for testing)")
@click.option("--label-col", default=None, help="Column name for labels in GeoPackage (default: nin_name)")
@click.option("--clip-mode", default=None, type=click.Choice(["buffer", "square"]),
              help="Clipping mode: 'buffer' for rounded polygon buffer (default), 'square' for rectangular bounding box")
@click.option("--seed", default=None, type=int, help="Random seed for reproducible sampling (default: 42)")
def prepare_polygon(config, rgb, ae, labels, output, padding, data_dir_name, labels_dir_name, max_samples, label_col, clip_mode, seed):
    """
    Prepare data in polygon-centric mode: one image per polygon with context padding.
    Each output image contains a single polygon with surrounding context.

    Options can be provided via command line or a YAML config file (--config).
    Command line options override config file values.
    """
    # Load config file if provided
    cfg = load_config(config)
    cfg_polygon = cfg.prepare_polygon if cfg and cfg.prepare_polygon else None

    # Merge config with CLI options (CLI takes precedence)
    final_rgb = rgb or (cfg_polygon.rgb if cfg_polygon else None)
    final_ae = ae or (cfg_polygon.ae if cfg_polygon else None)
    final_labels = labels or (cfg_polygon.labels if cfg_polygon else None)
    final_output = output or (cfg_polygon.output if cfg_polygon else None)
    final_padding = padding if padding is not None else (cfg_polygon.padding if cfg_polygon else 100.0)
    final_data_dir_name = data_dir_name or (cfg_polygon.data_dir_name if cfg_polygon else "data")
    final_labels_dir_name = labels_dir_name or (cfg_polygon.labels_dir_name if cfg_polygon else "labels")
    final_max_samples = max_samples if max_samples is not None else (cfg_polygon.max_samples if cfg_polygon else None)
    final_label_col = label_col or (cfg_polygon.label_col if cfg_polygon else "nin_name")
    final_clip_mode = clip_mode or (cfg_polygon.clip_mode if cfg_polygon else "buffer")
    final_seed = seed if seed is not None else (cfg_polygon.seed if cfg_polygon else 42)

    # Metadata column filtering from prepare_polygon config (moved from metadata section)
    include_columns = cfg_polygon.include_columns if cfg_polygon and hasattr(cfg_polygon, 'include_columns') else None
    exclude_columns = cfg_polygon.exclude_columns if cfg_polygon and hasattr(cfg_polygon, 'exclude_columns') else None

    # Embedding configuration from config
    embedding_levels = cfg_polygon.embedding_levels if cfg_polygon and hasattr(cfg_polygon, 'embedding_levels') else None
    aggregation_methods = cfg_polygon.aggregation_methods if cfg_polygon and hasattr(cfg_polygon, 'aggregation_methods') else None

    # GeoTIFF save option from config
    save_geotiff = cfg_polygon.save_geotiff if cfg_polygon and hasattr(cfg_polygon, 'save_geotiff') else False

    # Validate required options
    if not all([final_rgb, final_ae, final_labels, final_output]):
        raise click.UsageError("Missing required options: --rgb, --ae, --labels, --output (or provide via config file)")

    logger.info(f"Starting polygon-centric data preparation...")
    logger.info(f"Context padding: {final_padding} meters")
    logger.info(f"Clip mode: {final_clip_mode}")
    if include_columns:
        logger.info(f"Including columns: {include_columns}")
    if exclude_columns:
        logger.info(f"Excluding columns: {exclude_columns}")
    if embedding_levels and aggregation_methods:
        logger.info(f"Will compute embeddings at levels: {embedding_levels}")
        logger.info(f"Using aggregation methods: {aggregation_methods}")

    process_dataset_polygon_centric(
        rgb_path=final_rgb,
        ae_path=final_ae,
        labels_path=final_labels,
        output_dir=final_output,
        padding_meters=final_padding,
        data_name=final_data_dir_name,
        labels_name=final_labels_dir_name,
        max_samples=final_max_samples,
        label_col=final_label_col,
        clip_mode=final_clip_mode,
        include_columns=include_columns,
        exclude_columns=exclude_columns,
        seed=final_seed,
        embedding_levels=embedding_levels,
        aggregation_methods=aggregation_methods,
        save_geotiff=save_geotiff
    )
    logger.success(f"Polygon-centric preparation complete. Output saved to {final_output}")




@cli.command()
@click.option("--config", type=click.Path(exists=True), help="Path to YAML config file")
@click.option("--predictions-raster", help="Path to prediction raster (TIF)")
@click.option("--grid", help="Path to grid GeoPackage")
@click.option("--output", help="Path to output GeoPackage")
@click.option("--csv-mapping", help="Path to CSV file with class mapping (class_id, nin_kode, nin_hovedtyper)")
@click.option("--selection-mode", type=click.Choice(['single_class', 'multi_class']), help="Selection mode")
@click.option("--target-class", help="Target class name for single_class mode (e.g., 'Snøleie')")
@click.option("--target-classes", help="Comma-separated list of target classes for multi_class mode")
@click.option("--selection-strategy", type=click.Choice(['top', 'bottom', 'random', 'all']), help="Selection strategy ('all' selects all predictions)")
@click.option("--n-per-grid", type=int, help="Number of predictions per grid cell")
@click.option("--min-area", type=float, help="Minimum polygon area in m2")
@click.option("--max-area", type=float, help="Maximum polygon area in m2")
@click.option("--window-size", type=int, help="Window size for raster reading (pixels)")
@click.option("--overlap", type=int, help="Window overlap (pixels)")
@click.option("--n-workers", type=int, help="Number of parallel workers")
@click.option("--seed", type=int, help="Random seed for reproducibility")
@click.option("--grid-id-col", help="Column name for grid cell ID")
@click.option("--test-mode", is_flag=True, help="Process only first 10 windows (deprecated, use --n-windows)")
@click.option("--n-windows", type=int, help="Process only first N windows (overrides --test-mode)")
@click.option("--dissolve/--no-dissolve", default=None, help="Dissolve touching polygons of same class (default: from config or False)")
@click.option("--prob-aggregation", type=click.Choice(['centroid', 'mean', 'median']), help="Probability aggregation method (default: median)")
def prepare_predictions_raster(
    config, predictions_raster, grid, output, csv_mapping,
    selection_mode, target_class, target_classes, selection_strategy,
    n_per_grid, min_area, max_area, window_size, overlap,
    n_workers, seed, grid_id_col, test_mode, n_windows, dissolve, prob_aggregation
):
    """
    Prepare predictions from raster file (RECOMMENDED - faster than GeoPackage).

    Reads prediction raster block-by-block and vectorizes target classes with full
    probability distributions. Calculates uncertainty metrics and selects top/bottom/random/all
    predictions per grid cell.

    Example:
        fiftyone-tools prepare-predictions-raster --config config.yaml
    """
    # Load config if provided
    cfg = load_config(config) if config else None

    # Priority: CLI args > config > defaults
    if cfg and hasattr(cfg, 'prepare_predictions_raster'):
        prep_cfg = cfg.prepare_predictions_raster
        final_predictions_raster = predictions_raster or prep_cfg.predictions_raster
        final_grid = grid or prep_cfg.grid
        final_output = output or prep_cfg.output
        final_csv_mapping = csv_mapping or prep_cfg.csv_mapping

        # Handle target_classes (can be str or list)
        if target_class:
            final_target_classes = target_class
        elif target_classes:
            final_target_classes = target_classes.split(',')
        else:
            final_target_classes = getattr(prep_cfg, 'target_classes', None)

        final_selection_strategy = selection_strategy or prep_cfg.selection_strategy
        final_max_per_window = n_per_grid if n_per_grid is not None else prep_cfg.max_per_window
        final_geographic_sampling = getattr(prep_cfg, 'geographic_sampling', None)
        final_min_area = min_area if min_area is not None else getattr(prep_cfg, 'min_area', None)
        final_max_area = max_area if max_area is not None else getattr(prep_cfg, 'max_area', None)
        final_window_size = window_size if window_size is not None else getattr(prep_cfg, 'window_size', 1024)
        final_overlap = overlap if overlap is not None else getattr(prep_cfg, 'overlap', 128)
        final_n_workers = n_workers if n_workers is not None else getattr(prep_cfg, 'n_workers', 8)
        final_seed = seed if seed is not None else prep_cfg.seed
        final_grid_id_col = grid_id_col or prep_cfg.grid_id_col
        final_test_mode = test_mode or getattr(prep_cfg, 'test_mode', False)
        final_n_windows = n_windows if n_windows is not None else getattr(prep_cfg, 'n_windows', None)
        final_dissolve = dissolve if dissolve is not None else getattr(prep_cfg, 'dissolve', False)
        final_prob_aggregation = prob_aggregation or getattr(prep_cfg, 'prob_aggregation', 'median')
    else:
        # Use CLI args with defaults
        final_predictions_raster = predictions_raster
        final_grid = grid
        final_output = output
        final_csv_mapping = csv_mapping

        # Handle target_classes from CLI
        if target_class:
            final_target_classes = target_class
        elif target_classes:
            final_target_classes = target_classes.split(',')
        else:
            final_target_classes = None

        final_selection_strategy = selection_strategy or 'top'
        final_max_per_window = n_per_grid if n_per_grid is not None else 50
        final_geographic_sampling = None
        final_min_area = min_area
        final_max_area = max_area
        final_window_size = window_size if window_size is not None else 1024
        final_overlap = overlap if overlap is not None else 128
        final_n_workers = n_workers if n_workers is not None else 8
        final_seed = seed if seed is not None else 42
        final_grid_id_col = grid_id_col or 'id'
        final_test_mode = test_mode
        final_n_windows = n_windows
        final_dissolve = dissolve if dissolve is not None else False
        final_prob_aggregation = prob_aggregation or 'median'

    # Validation
    if not final_predictions_raster:
        raise click.UsageError("--predictions-raster is required (or set in config)")
    if not final_grid:
        raise click.UsageError("--grid is required (or set in config)")
    if not final_output:
        raise click.UsageError("--output is required (or set in config)")
    if not final_csv_mapping:
        raise click.UsageError("--csv-mapping is required (or set in config)")

    logger.info(f"Starting raster-based predictions preparation...")

    # Run processing
    process_predictions_from_raster(
        predictions_raster=final_predictions_raster,
        grid_path=final_grid,
        output_path=final_output,
        csv_mapping=final_csv_mapping,
        target_classes=final_target_classes,
        selection_strategy=final_selection_strategy,
        max_per_window=final_max_per_window,
        min_area=final_min_area,
        max_area=final_max_area,
        window_size=final_window_size,
        overlap=final_overlap,
        n_workers=final_n_workers,
        seed=final_seed,
        grid_id_col=final_grid_id_col,
        test_mode=final_test_mode,
        n_windows=final_n_windows,
        dissolve=final_dissolve,
        prob_aggregation=final_prob_aggregation,
        geographic_sampling=final_geographic_sampling
    )

    logger.success(f"Raster predictions preparation complete. Output saved to {final_output}")


@cli.command()
@click.option("--config", type=click.Path(exists=True), help="Path to YAML config file")
@click.option("--input", "input_path", help="Path to input GeoPackage with polygons")
@click.option("--output", "output_path", help="Path to output enriched GeoPackage")
@click.option("--dtm", help="Path to DTM raster (1m resolution)")
@click.option("--twi", help="Path to TWI raster")
@click.option("--kommuner", help="Path to kommuner GeoPackage")
@click.option("--fylker", help="Path to fylker GeoPackage")
@click.option("--bioklimatiske-soner", help="Path to bioklimatiske soner shapefile")
@click.option("--bioklimatiske-seksjoner", help="Path to bioklimatiske seksjoner shapefile")
@click.option("--bioklimatiske-soner-seksjoner", help="Path to combined bioklimatiske soner/seksjoner GeoPackage")
@click.option("--rgb-mosaic", help="Path to RGB mosaic footprint GeoPackage")
@click.option("--dtm-mosaic", help="Path to DTM mosaic footprint GeoPackage")
def extract(config, input_path, output_path, dtm, twi, kommuner, fylker,
            bioklimatiske_soner, bioklimatiske_seksjoner, bioklimatiske_soner_seksjoner, rgb_mosaic, dtm_mosaic):
    """
    Extract metadata and enrich a GeoPackage with additional attributes.

    Extracts geographic, terrain, administrative, biogeographic, and data
    provenance information for each polygon.

    Output columns added:
    - latitude, longitude (WGS84 centroid)
    - area_m2 (polygon area)
    - elevation_mean, elevation_std, slope_mean, slope_std (from DTM)
    - twi_mean, twi_std (from TWI)
    - kommune, fylke (administrative boundaries)
    - bioklimatisk_sone, bioklimatisk_seksjon (biogeographic zones)
    - bioklimatisk_sone_seksjon (combined bioclimatic zone)
    - rgb_project, rgb_year (RGB mosaic provenance)
    - dtm_project, dtm_year (DTM mosaic provenance)

    Options can be provided via command line or a YAML config file (--config).
    Command line options override config file values.
    """
    # Load config file if provided
    cfg = load_config(config)
    cfg_extract = cfg.extract if cfg and cfg.extract else None

    # Merge config with CLI options (CLI takes precedence)
    final_input = input_path or (cfg_extract.input if cfg_extract else None)
    final_output = output_path or (cfg_extract.output if cfg_extract else None)
    final_dtm = dtm or (cfg_extract.dtm if cfg_extract else None)
    final_twi = twi or (cfg_extract.twi if cfg_extract else None)
    final_kommuner = kommuner or (cfg_extract.kommuner if cfg_extract else None)
    final_fylker = fylker or (cfg_extract.fylker if cfg_extract else None)
    final_bioklimatiske_soner = bioklimatiske_soner or (cfg_extract.bioklimatiske_soner if cfg_extract else None)
    final_bioklimatiske_seksjoner = bioklimatiske_seksjoner or (cfg_extract.bioklimatiske_seksjoner if cfg_extract else None)
    final_bioklimatiske_soner_seksjoner = bioklimatiske_soner_seksjoner or (cfg_extract.bioklimatiske_soner_seksjoner if cfg_extract else None)
    final_rgb_mosaic = rgb_mosaic or (cfg_extract.rgb_mosaic if cfg_extract else None)
    final_dtm_mosaic = dtm_mosaic or (cfg_extract.dtm_mosaic if cfg_extract else None)

    # Validate required options
    if not final_input:
        raise click.UsageError("Missing required option: --input (or provide via config file)")
    if not final_output:
        raise click.UsageError("Missing required option: --output (or provide via config file)")

    logger.info("Starting metadata extraction...")
    logger.info(f"  Input: {final_input}")
    logger.info(f"  Output: {final_output}")

    if final_dtm:
        logger.info(f"  DTM: {final_dtm}")
    if final_twi:
        logger.info(f"  TWI: {final_twi}")
    if final_kommuner:
        logger.info(f"  Kommuner: {final_kommuner}")
    if final_fylker:
        logger.info(f"  Fylker: {final_fylker}")
    if final_bioklimatiske_soner:
        logger.info(f"  Bioklimatiske soner: {final_bioklimatiske_soner}")
    if final_bioklimatiske_seksjoner:
        logger.info(f"  Bioklimatiske seksjoner: {final_bioklimatiske_seksjoner}")
    if final_bioklimatiske_soner_seksjoner:
        logger.info(f"  Bioklimatiske soner/seksjoner: {final_bioklimatiske_soner_seksjoner}")
    if final_rgb_mosaic:
        logger.info(f"  RGB mosaic: {final_rgb_mosaic}")
    if final_dtm_mosaic:
        logger.info(f"  DTM mosaic: {final_dtm_mosaic}")

    run_extraction(
        input_path=final_input,
        output_path=final_output,
        dtm_path=final_dtm,
        twi_path=final_twi,
        kommuner_path=final_kommuner,
        fylker_path=final_fylker,
        bioklimatiske_soner_path=final_bioklimatiske_soner,
        bioklimatiske_seksjoner_path=final_bioklimatiske_seksjoner,
        bioklimatiske_soner_seksjoner_path=final_bioklimatiske_soner_seksjoner,
        rgb_mosaic_path=final_rgb_mosaic,
        dtm_mosaic_path=final_dtm_mosaic
    )

    logger.success(f"Extraction complete. Output saved to {final_output}")


@cli.command()
@click.option("--config", type=click.Path(exists=True), help="Path to YAML config file")
@click.option("--data-dir", type=click.Path(exists=True), help="Directory containing processed data")
@click.option("--dataset-name", default=None, help="Name of the FiftyOne dataset")
@click.option("--compute-embeddings/--no-compute-embeddings", default=None, help="Compute embeddings from AlphaEarth data")
@click.option('--data-dir-name', default=None, help='Name of the data directory (default: data)')
@click.option('--labels-dir-name', default=None, help='Name of the labels directory (default: labels)')
@click.option('--compute-viz/--no-compute-viz', default=None, help='Compute UMAP visualization and similarity.')
@click.option('--qml-style', help='Path to QGIS QML style file for color mapping.', type=click.Path(exists=True))
@click.option('--opacity', default=None, type=float, help='Label fill opacity: 0.0 = transparent, 1.0 = fully filled (default: 0.5)')
@click.option('--embedding-mode', default=None, type=click.Choice(["detection", "sample", "both"]),
              help='Embedding mode: detection=polygon mask only (default), sample=whole tile, both=both')
@click.option('--aggregation-method', default=None, type=click.Choice(["mean", "median", "trimmed_mean_10", "trimmed_mean_20"]),
              help='Method to aggregate pixel embeddings: mean (default), median, trimmed_mean_10, trimmed_mean_20')
def visualize(config, data_dir, dataset_name, compute_embeddings, data_dir_name, labels_dir_name, compute_viz, qml_style, opacity, embedding_mode, aggregation_method):
    """
    Import processed data into FiftyOne and launch the App.

    Options can be provided via command line or a YAML config file (--config).
    Command line options override config file values.
    """
    # Load config file if provided
    cfg = load_config(config)
    cfg_viz = cfg.visualize if cfg and cfg.visualize else None
    cfg_fields = cfg.fields if cfg else None

    # Merge config with CLI options (CLI takes precedence)
    final_data_dir = data_dir or (cfg_viz.data_dir if cfg_viz else None)
    final_dataset_name = dataset_name or (cfg_viz.dataset_name if cfg_viz else "geospatial_dataset")
    final_compute_embeddings = compute_embeddings if compute_embeddings is not None else (cfg_viz.compute_embeddings if cfg_viz else True)
    final_data_dir_name = data_dir_name or (cfg_viz.data_dir_name if cfg_viz else "data")
    final_labels_dir_name = labels_dir_name or (cfg_viz.labels_dir_name if cfg_viz else "labels")
    final_compute_viz = compute_viz if compute_viz is not None else (cfg_viz.compute_viz if cfg_viz else True)
    final_qml_style = qml_style or (cfg_viz.qml_style if cfg_viz else None)
    final_opacity = opacity if opacity is not None else (cfg_viz.opacity if cfg_viz else 0.5)

    # Dataset type configuration
    final_dataset_type = cfg_viz.dataset_type if cfg_viz and hasattr(cfg_viz, 'dataset_type') else "COCODetectionDataset"
    final_label_types = cfg_viz.label_types if cfg_viz and hasattr(cfg_viz, 'label_types') else None

    # New field configuration
    final_sample_fields = cfg_fields.sample_fields if cfg_fields and hasattr(cfg_fields, 'sample_fields') else None
    final_annotation_fields = cfg_fields.annotation_fields if cfg_fields and hasattr(cfg_fields, 'annotation_fields') else None
    final_promote_annotations = cfg_fields.promote_annotations_to_sample_fields if cfg_fields and hasattr(cfg_fields, 'promote_annotations_to_sample_fields') else None

    # Validate required options
    if not final_data_dir:
        raise click.UsageError("Missing required option: --data-dir (or provide via config file)")

    logger.info(f"Importing dataset '{final_dataset_name}' from {final_data_dir}...")
    final_dataset_name = final_dataset_name or f"dataset_{Path(final_data_dir).name}"

    dataset = visualize_dataset(
        data_dir=final_data_dir,
        dataset_name=final_dataset_name,
        dataset_type=final_dataset_type,
        label_types=final_label_types,
        compute_viz=final_compute_viz if final_compute_embeddings else False,
        overwrite=True,
        persistent=True,
        max_samples=None,
        opacity=final_opacity,
        sample_fields=final_sample_fields,
        annotation_fields=final_annotation_fields,
        promote_annotations_to_sample_fields=final_promote_annotations,
        randomize=False
    )

    session = fo.launch_app(dataset)

    # Check if dataset has float fields and set up sorted view for Sort by dropdown
    float_fields = []
    schema = dataset.get_field_schema()
    for field_name, field in schema.items():
        # Check for numeric field types
        if field.__class__.__name__ in ['FloatField', 'IntField']:
            # Skip certain system fields
            if field_name not in ['id', 'filepath', 'tags']:
                float_fields.append(field_name)

    # If float fields exist, create a sorted view to populate the Sort by dropdown
    if float_fields:
        # Use the first float field for initial sorting
        sort_field = float_fields[0]
        logger.info(f"Detected {len(float_fields)} numeric fields for sorting")
        if len(float_fields) <= 10:
            logger.info(f"  Available fields: {float_fields}")
        else:
            logger.info(f"  Sample fields: {float_fields[:10]}...")
        logger.info(f"Setting up sorted view by '{sort_field}' to enable Sort by dropdown")

        # IMPORTANT: FiftyOne UI behavior - to make all numeric fields appear in the Sort by dropdown:
        # 1. First sort by any field that's already visible in the dropdown
        # 2. Then all other numeric fields will become available for sorting
        # This initial sort_by() call ensures the dropdown is populated
        view = dataset.sort_by(sort_field)
        session.view = view

        logger.info("TIP: In the UI, sort by any visible field first to reveal all numeric fields in the dropdown")

    logger.info("App launched. Point your web browser to http://localhost:5151")
    session.wait()

@cli.command()
@click.option("--labels", required=True, help="Path to Labels GeoPackage")
def list_columns(labels):
    """
    List all available columns in a GeoPackage file.

    This helps identify which columns can be used with --label-col
    or included/excluded in metadata configuration.
    """
    logger.info(f"Reading columns from: {labels}")

    try:
        gdf = gpd.read_file(labels, rows=1)  # Read just one row for speed
        columns = [c for c in gdf.columns if c != "geometry"]

        logger.info(f"Available columns ({len(columns)}):")
        logger.info("-" * 40)
        for col in columns:
            dtype = gdf[col].dtype
            logger.info(f"  {col:<30} ({dtype})")

        logger.info("-" * 40)
        logger.info(f"To include specific columns in metadata, add to your config.yaml:")
        logger.info("metadata:")
        logger.info("  include_columns:")
        for col in columns[:3]:
            logger.info(f"    - {col}")
        logger.info("    # ...")

    except Exception as e:
        raise click.ClickException(f"Error reading GeoPackage: {e}")


@cli.command()
@click.option("--labels", help="Path to Labels GeoPackage (optional)")
@click.option("--data-dir", type=click.Path(exists=True), help="Path to prepared data directory (optional)")
@click.option("--dataset-name", help="Name of existing FiftyOne dataset (optional)")
def list_fields(labels, data_dir, dataset_name):
    """
    List all available fields from multiple sources.

    Shows fields from:
    - GeoPackage columns (if --labels provided)
    - COCO JSON annotations (if --data-dir provided)
    - FiftyOne dataset (if --dataset-name provided)

    This helps understand which fields are available and where they appear.
    """
    import json

    logger.info("=" * 60)
    logger.info("FIELD INVENTORY")
    logger.info("=" * 60)

    # 1. GeoPackage columns
    if labels:
        logger.info(f"[1] GEOPACKAGE COLUMNS ({labels})")
        logger.info("-" * 40)
        try:
            gdf = gpd.read_file(labels, rows=1)
            columns = [c for c in gdf.columns if c != "geometry"]
            for col in columns:
                dtype = gdf[col].dtype
                logger.info(f"  {col:<35} ({dtype})")
            logger.info(f"  Total: {len(columns)} columns")
        except Exception as e:
            logger.info(f"  Error reading GeoPackage: {e}")

    # 2. COCO JSON fields
    if data_dir:
        instances_path = Path(data_dir) / "instances.json"
        if instances_path.exists():
            logger.info(f"[2] COCO JSON ANNOTATION FIELDS ({instances_path})")
            logger.info("-" * 40)
            try:
                with open(instances_path) as f:
                    coco = json.load(f)

                # Get fields from first annotation
                if coco.get("annotations"):
                    ann = coco["annotations"][0]
                    standard_fields = {"id", "image_id", "category_id", "segmentation", "bbox", "area", "iscrowd"}

                    logger.info("  Standard COCO fields:")
                    for field in sorted(standard_fields):
                        if field in ann:
                            logger.info(f"    {field}")

                    # Check for custom attributes
                    if "attributes" in ann:
                        logger.info("\n  Custom attributes (from GeoPackage):")
                        for attr, val in ann["attributes"].items():
                            dtype = type(val).__name__
                            logger.info(f"    {attr:<33} ({dtype})")
                        logger.info(f"  Total custom attributes: {len(ann['attributes'])}")

                    # Check for top-level custom fields
                    extra_fields = set(ann.keys()) - standard_fields - {"attributes"}
                    if extra_fields:
                        logger.info("\n  Other fields:")
                        for field in sorted(extra_fields):
                            logger.info(f"    {field}")
            except Exception as e:
                logger.info(f"  Error reading COCO JSON: {e}")
        else:
            logger.info(f"[2] COCO JSON: Not found at {instances_path}")

    # 3. FiftyOne dataset fields
    if dataset_name:
        logger.info(f"[3] FIFTYONE DATASET FIELDS ({dataset_name})")
        logger.info("-" * 40)
        try:
            if fo.dataset_exists(dataset_name):
                dataset = fo.load_dataset(dataset_name)

                # Sample-level fields
                logger.info("  Sample-level fields (PRIMITIVES/METADATA):")
                schema = dataset.get_field_schema()
                for name, field in schema.items():
                    field_type = type(field).__name__
                    logger.info(f"    {name:<33} ({field_type})")

                # Detection-level fields
                label_field = None
                for field_name in ["categories_segmentations", "segmentations", "categories"]:
                    if field_name in schema:
                        label_field = field_name
                        break

                if label_field:
                    logger.info(f"  Detection-level fields ({label_field}):")
                    # Get a sample detection to see its fields
                    sample = dataset.first()
                    if sample and sample[label_field]:
                        det = sample[label_field].detections[0] if sample[label_field].detections else None
                        if det:
                            # Standard detection fields
                            standard_det_fields = {'id', 'label', 'bounding_box', 'mask', 'mask_path',
                                                   'confidence', 'index', 'tags', 'attributes',
                                                   'iscrowd', 'supercategory', 'embedding'}
                            logger.info("    Standard fields:")
                            for name in sorted(det.field_names):
                                if name in standard_det_fields:
                                    val = det.get_field(name)
                                    dtype = type(val).__name__ if val is not None else 'None'
                                    logger.info(f"      {name:<31} ({dtype})")

                            # Custom fields from GeoPackage
                            custom_fields = [n for n in det.field_names if n not in standard_det_fields]
                            if custom_fields:
                                logger.info("\n    Custom fields (from GeoPackage):")
                                for name in sorted(custom_fields):
                                    val = det.get_field(name)
                                    dtype = type(val).__name__ if val is not None else 'None'
                                    logger.info(f"      {name:<31} ({dtype})")
            else:
                logger.info(f"  Dataset '{dataset_name}' not found")
        except Exception as e:
            logger.info(f"  Error accessing FiftyOne dataset: {e}")

    # Summary and recommendations
    logger.info("\n" + "=" * 60)
    logger.info("NOTES")
    logger.info("=" * 60)
    logger.info("""
  Custom metadata fields from GeoPackage:
  - Are stored at top-level in COCO JSON annotations
  - Are imported as dynamic fields on Detection objects
  - Field names with hyphens are converted: NA-TA03 -> NA_TA03

  To see custom fields in FiftyOne sidebar:
  1. Expand 'categories_segmentations' in LABELS section
  2. Click the '+' or gear icon to add fields to filter panel
  3. Or hover over a detection to see all fields in tooltip
  4. Use the 'Fields' panel (top-right) to manage visible fields

  Standard FiftyOne computed fields (always available):
  - metadata.size_bytes, metadata.mime_type
  - metadata.width, metadata.height, metadata.num_channels
  - id, filepath, created_at, last_modified_at
""")



@cli.command()
@click.option("--config", type=click.Path(exists=True), required=True, help="Path to YAML config file")
@click.option("--skip-predictions", is_flag=True, help="Skip prepare-predictions-raster step")
@click.option("--skip-extract", is_flag=True, help="Skip extract step")
@click.option("--skip-polygon", is_flag=True, help="Skip prepare-polygon step")
def pipeline(config, skip_predictions, skip_extract, skip_polygon):
    """
    Run the complete pipeline: predictions → extract → polygons.

    Executes the following commands in sequence based on config:
    1. prepare-predictions-raster: Process prediction raster into polygons
    2. extract: Enrich polygons with metadata from various sources
    3. prepare-polygon: Prepare final dataset for visualization

    Each step uses the output of the previous step as input.
    Individual steps can be skipped using --skip-* flags.

    Example:
        fiftyone-tools pipeline --config pipeline.yaml
        fiftyone-tools pipeline --config pipeline.yaml --skip-predictions
    """
    import sys
    from pathlib import Path

    # Load config
    cfg = load_config(config)
    if not cfg:
        raise click.UsageError("Config file is required for pipeline command")

    logger.info("=" * 60)
    logger.info("Starting FiftyOne Tools Pipeline")
    logger.info("=" * 60)

    # Track outputs for chaining
    predictions_output = None
    extract_output = None

    # Step 1: Prepare predictions from raster
    if not skip_predictions:
        if not cfg.prepare_predictions_raster:
            logger.warning("No prepare_predictions_raster config found, skipping...")
        else:
            logger.info("\n[1/3] Running prepare-predictions-raster...")
            logger.info("-" * 40)

            prep_cfg = cfg.prepare_predictions_raster
            predictions_output = prep_cfg.output

            if not predictions_output:
                raise click.UsageError("prepare_predictions_raster.output is required in config")

            try:
                process_predictions_from_raster(
                    predictions_raster=prep_cfg.predictions_raster,
                    grid_path=prep_cfg.grid,
                    output_path=predictions_output,
                    csv_mapping=prep_cfg.csv_mapping,
                    target_classes=prep_cfg.target_classes,
                    selection_strategy=prep_cfg.selection_strategy,
                    max_per_window=prep_cfg.max_per_window,
                    min_area=prep_cfg.min_area,
                    max_area=prep_cfg.max_area,
                    window_size=prep_cfg.window_size,
                    overlap=prep_cfg.overlap,
                    n_workers=prep_cfg.n_workers,
                    seed=prep_cfg.seed,
                    grid_id_col=prep_cfg.grid_id_col,
                    test_mode=prep_cfg.test_mode,
                    n_windows=prep_cfg.n_windows,
                    dissolve=prep_cfg.dissolve,
                    prob_aggregation=prep_cfg.prob_aggregation,
                    geographic_sampling=prep_cfg.geographic_sampling
                )
                logger.success(f"✓ Predictions prepared: {predictions_output}")
            except Exception as e:
                logger.error(f"✗ Failed to prepare predictions: {e}")
                sys.exit(1)
    else:
        logger.info("\n[1/3] Skipping prepare-predictions-raster (--skip-predictions)")
        # Try to get output from config for next step
        if cfg.prepare_predictions_raster and cfg.prepare_predictions_raster.output:
            predictions_output = cfg.prepare_predictions_raster.output

    # Step 2: Extract metadata
    if not skip_extract:
        if not cfg.extract:
            logger.warning("No extract config found, skipping...")
        else:
            logger.info("\n[2/3] Running extract...")
            logger.info("-" * 40)

            ext_cfg = cfg.extract

            # Use predictions output as input if available, otherwise use config input
            input_path = predictions_output if predictions_output else ext_cfg.input
            extract_output = ext_cfg.output

            if not input_path:
                raise click.UsageError("No input for extract step. Run predictions step or set extract.input in config")
            if not extract_output:
                raise click.UsageError("extract.output is required in config")

            try:
                run_extraction(
                    input_path=input_path,
                    output_path=extract_output,
                    dtm_path=ext_cfg.dtm,
                    twi_path=ext_cfg.twi,
                    kommuner_path=ext_cfg.kommuner,
                    fylker_path=ext_cfg.fylker,
                    bioklimatiske_soner_path=ext_cfg.bioklimatiske_soner,
                    bioklimatiske_seksjoner_path=ext_cfg.bioklimatiske_seksjoner,
                    rgb_mosaic_path=ext_cfg.rgb_mosaic,
                    dtm_mosaic_path=ext_cfg.dtm_mosaic
                )
                logger.success(f"✓ Metadata extracted: {extract_output}")
            except Exception as e:
                logger.error(f"✗ Failed to extract metadata: {e}")
                sys.exit(1)
    else:
        logger.info("\n[2/3] Skipping extract (--skip-extract)")
        # Try to get output from config for next step
        if cfg.extract and cfg.extract.output:
            extract_output = cfg.extract.output

    # Step 3: Prepare polygons
    if not skip_polygon:
        if not cfg.prepare_polygon:
            logger.warning("No prepare_polygon config found, skipping...")
        else:
            logger.info("\n[3/3] Running prepare-polygon...")
            logger.info("-" * 40)

            poly_cfg = cfg.prepare_polygon

            # Use extract output as labels if available, otherwise use config labels
            labels_path = extract_output if extract_output else poly_cfg.labels

            if not labels_path:
                raise click.UsageError("No labels for prepare-polygon step. Run extract step or set prepare_polygon.labels in config")
            if not poly_cfg.output:
                raise click.UsageError("prepare_polygon.output is required in config")

            # Get metadata config for column filtering
            cfg_meta = cfg.metadata if cfg else None
            include_columns = cfg_meta.include_columns if cfg_meta else None
            exclude_columns = cfg_meta.exclude_columns if cfg_meta else None

            # Get embedding and save_geotiff config options
            embedding_levels = poly_cfg.embedding_levels if hasattr(poly_cfg, 'embedding_levels') else None
            aggregation_methods = poly_cfg.aggregation_methods if hasattr(poly_cfg, 'aggregation_methods') else None
            save_geotiff = poly_cfg.save_geotiff if hasattr(poly_cfg, 'save_geotiff') else False

            try:
                process_dataset_polygon_centric(
                    rgb_path=poly_cfg.rgb,
                    ae_path=poly_cfg.ae,
                    labels_path=labels_path,
                    output_dir=poly_cfg.output,
                    padding_meters=poly_cfg.padding,
                    data_name=poly_cfg.data_dir_name,
                    labels_name=poly_cfg.labels_dir_name,
                    max_samples=poly_cfg.max_samples,
                    label_col=poly_cfg.label_col,
                    clip_mode=poly_cfg.clip_mode,
                    include_columns=include_columns,
                    exclude_columns=exclude_columns,
                    seed=poly_cfg.seed,
                    embedding_levels=embedding_levels,
                    aggregation_methods=aggregation_methods,
                    save_geotiff=save_geotiff
                )
                logger.success(f"✓ Polygons prepared: {poly_cfg.output}")
            except Exception as e:
                logger.error(f"✗ Failed to prepare polygons: {e}")
                sys.exit(1)
    else:
        logger.info("\n[3/3] Skipping prepare-polygon (--skip-polygon)")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline Complete!")
    logger.info("=" * 60)

    if cfg.prepare_polygon and cfg.prepare_polygon.output:
        logger.info(f"\nFinal output: {cfg.prepare_polygon.output}")
        logger.info("\nNext steps:")
        logger.info("  1. Visualize the dataset:")
        logger.info(f"     fiftyone-tools visualize --config {config}")
        logger.info("  2. Or specify the data directory:")
        logger.info(f"     fiftyone-tools visualize --data-dir {cfg.prepare_polygon.output}")


@cli.command()
@click.option("--dataset-name", required=True, help="Name of the FiftyOne dataset")
@click.option("--labels", required=True, help="Path to original GeoPackage (source of geometries)")
@click.option("--output", required=True, help="Path to output GeoPackage")
@click.option("--tags", multiple=True, help="List of sample tags to filter by")
@click.option("--label-tags", multiple=True, help="List of label tags to filter by")
@click.option("--id-col", default="geom_id", help="Column name in GeoPackage for unique ID (default: geom_id)")
@click.option("--fo-field", default="geom_id", help="Field name in FiftyOne for unique ID (default: geom_id)")
@click.option("--tag-column", default="sample_tags", help="Name of column to add with tag names (default: sample_tags). Set to empty string to disable.")
def export_view(dataset_name, labels, output, tags, label_tags, id_col, fo_field, tag_column):
    """
    Export tagged samples/detections to a new GeoPackage.

    Filters the source GeoPackage using unique IDs extracted from
    tagged samples in FiftyOne. Works with both image classification and
    COCO detection datasets. Automatically detects dataset type and extracts
    IDs from the appropriate level (sample or detection).

    Optionally adds a column containing the tag names for each exported feature.

    Example:
        export-view --dataset-name my_dataset --labels predictions.gpkg \
            --output flagged_predictions.gpkg --tags "review_needed"

    Example (image classification):
        export-view --dataset-name image_classification_tiles --labels tiles.gpkg \
            --output tagged_tiles.gpkg --tags "mountain" "coastline"
    """
    logger.info(f"Exporting view from '{dataset_name}'...")

    # Convert tuples to lists if needed
    tags_list = list(tags) if tags else None
    label_tags_list = list(label_tags) if label_tags else None

    # Convert empty string to None to disable tag column
    final_tag_column = tag_column if tag_column else None

    result = export_view_to_geopackage(
        dataset_name=dataset_name,
        labels_path=labels,
        output_path=output,
        tags=tags_list,
        label_tags=label_tags_list,
        id_col=id_col,
        fo_field=fo_field,
        tag_column=final_tag_column
    )

    # Log summary statistics
    if result:
        logger.info(f"Export complete:")
        logger.info(f"  - Exported: {result['num_exported']} geometries")
        logger.info(f"  - Source had: {result['num_source']} geometries")
        logger.info(f"  - Dataset type: {result['dataset_type']}")
        if result['tags_found']:
            logger.info(f"  - Tags found: {sorted(result['tags_found'])}")


@cli.command()
@click.option("--config", type=click.Path(exists=True), help="Path to YAML config file")
@click.option("--rgb", help="Path to RGB mosaic GeoTIFF")
@click.option("--ae", help="Path to AlphaEarth mosaic GeoTIFF")
@click.option("--output", help="Output directory")
@click.option("--tile-size", type=int, default=512, help="Tile size in pixels (default: 512)")
@click.option("--aoi", help="Path to AOI shapefile/GeoPackage")
@click.option("--max-samples", type=int, help="Maximum number of tiles to generate")
@click.option("--sampling-strategy", type=click.Choice(["random", "grid"]), default="random",
              help="Sampling strategy: random or grid (default: random)")
@click.option("--seed", type=int, default=42, help="Random seed (default: 42)")
@click.option("--dtm", help="Path to DTM raster")
@click.option("--twi", help="Path to TWI raster")
@click.option("--kommuner", help="Path to municipality boundaries")
@click.option("--fylker", help="Path to county boundaries")
@click.option("--bioklimatiske-soner", help="Path to bioclimatic zones")
@click.option("--bioklimatiske-seksjoner", help="Path to bioclimatic sections")
@click.option("--bioklimatiske-soner-seksjoner", help="Path to combined bioclimatic zones GeoPackage")
@click.option("--rgb-mosaic", help="Path to RGB mosaic metadata")
@click.option("--dtm-mosaic", help="Path to DTM mosaic metadata")
@click.option("--n-workers", type=int, default=8, help="Number of parallel workers (default: 8)")
def prepare_image_classification(config, rgb, ae, output, tile_size, aoi, max_samples,
                                  sampling_strategy, seed, dtm, twi, kommuner, fylker,
                                  bioklimatiske_soner, bioklimatiske_seksjoner,
                                  bioklimatiske_soner_seksjoner,
                                  rgb_mosaic, dtm_mosaic, n_workers):
    """
    Generate fixed-size image tiles for classification tasks.

    Creates tiles from RGB and AlphaEarth mosaics, extracts embeddings and metadata,
    and outputs in FiftyOneImageClassificationDataset format.

    Example:
        prepare-image-classification --rgb /path/to/rgb.tif --ae /path/to/ae.tif \
            --output ./tiles --tile-size 512 --max-samples 1000
    """
    # Load config if provided
    cfg = None
    if config:
        cfg = load_config(config)
        if cfg and cfg.prepare_image_classification:
            cfg_pic = cfg.prepare_image_classification
            # Config values as defaults, CLI overrides
            rgb = rgb or cfg_pic.rgb
            ae = ae or cfg_pic.ae
            output = output or cfg_pic.output
            tile_size = tile_size if tile_size != 512 else cfg_pic.tile_size
            aoi = aoi or cfg_pic.aoi
            max_samples = max_samples or cfg_pic.max_samples
            sampling_strategy = sampling_strategy if sampling_strategy != "random" else cfg_pic.sampling_strategy
            seed = seed if seed != 42 else cfg_pic.seed
            dtm = dtm or cfg_pic.dtm
            twi = twi or cfg_pic.twi
            kommuner = kommuner or cfg_pic.kommuner
            fylker = fylker or cfg_pic.fylker
            bioklimatiske_soner = bioklimatiske_soner or cfg_pic.bioklimatiske_soner
            bioklimatiske_seksjoner = bioklimatiske_seksjoner or cfg_pic.bioklimatiske_seksjoner
            bioklimatiske_soner_seksjoner = bioklimatiske_soner_seksjoner or cfg_pic.bioklimatiske_soner_seksjoner
            rgb_mosaic = rgb_mosaic or cfg_pic.rgb_mosaic
            dtm_mosaic = dtm_mosaic or cfg_pic.dtm_mosaic
            n_workers = n_workers if n_workers != 8 else cfg_pic.n_workers

    # Validate required parameters
    if not rgb or not ae or not output:
        raise click.UsageError("Missing required parameters: --rgb, --ae, and --output")

    logger.info(f"Generating {tile_size}x{tile_size} tiles using {sampling_strategy} strategy")

    # Get aggregation methods and raster stats from config or use defaults
    aggregation_methods = ["median", "mean"]
    raster_stats = ["mean", "median", "min", "max"]

    if cfg and cfg.prepare_image_classification:
        aggregation_methods = cfg.prepare_image_classification.aggregation_methods or aggregation_methods
        raster_stats = cfg.prepare_image_classification.raster_stats or raster_stats

    # Process tiles
    process_tiles_for_classification(
        rgb_path=rgb,
        ae_path=ae,
        output_dir=output,
        tile_size=tile_size,
        aoi_path=aoi,
        max_samples=max_samples,
        sampling_strategy=sampling_strategy,
        seed=seed,
        dtm_path=dtm,
        twi_path=twi,
        kommuner_path=kommuner,
        fylker_path=fylker,
        bioklimatiske_soner_path=bioklimatiske_soner,
        bioklimatiske_seksjoner_path=bioklimatiske_seksjoner,
        bioklimatiske_soner_seksjoner_path=bioklimatiske_soner_seksjoner,
        rgb_mosaic_path=rgb_mosaic,
        dtm_mosaic_path=dtm_mosaic,
        raster_stats=raster_stats,
        aggregation_methods=aggregation_methods,
        n_workers=n_workers
    )

    logger.success(f"Image classification tiles prepared in {output}")


if __name__ == "__main__":
    cli()
