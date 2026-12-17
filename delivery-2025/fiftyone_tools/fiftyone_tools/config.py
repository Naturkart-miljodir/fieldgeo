
"""Configuration file handling for fiftyone-tools."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml


@dataclass
class PreparePolygonConfig:
    """Configuration for prepare-polygon command."""
    rgb: Optional[str] = None
    ae: Optional[str] = None
    labels: Optional[str] = None
    output: Optional[str] = None
    padding: float = 100.0
    clip_mode: str = "buffer"
    data_dir_name: str = "data"
    labels_dir_name: str = "labels"
    max_samples: Optional[int] = None
    label_col: str = "nin_name"
    seed: int = 42  # Random seed for reproducible sampling
    save_geotiff: bool = False  # Whether to save RGB patches as GeoTIFF (in addition to PNG)

    # Embedding computation configuration
    # Embedding levels to compute: ["segmentations", "detections", "sample"]
    # Legacy values still supported: ["seg_mask", "bbox", "image"]
    embedding_levels: Optional[List[str]] = None
    # Aggregation methods: ["mean", "median", "max", "percentile_75", "percentile_90"]
    aggregation_methods: Optional[List[str]] = None

    # Metadata column handling (moved from MetadataConfig)
    # Use EITHER include_columns OR exclude_columns, not both:
    # - include_columns: Whitelist approach - only these columns are included
    # - exclude_columns: Blacklist approach - all columns except these are included
    # If both are specified, exclude is applied after include (not recommended)
    include_columns: Optional[List[str]] = None
    exclude_columns: Optional[List[str]] = None



@dataclass
class MetadataConfig:
    """Configuration for metadata column handling."""
    # If include_columns is specified, only these columns are included
    # If empty/None, all columns are included (unless excluded)
    include_columns: Optional[List[str]] = None
    # Columns to exclude (applied after include filter)
    exclude_columns: Optional[List[str]] = None


@dataclass
class FieldsConfig:
    """Configuration for field visibility in FiftyOne."""
    # Sample-level fields to import from COCO image metadata
    sample_fields: Optional[List[str]] = None
    # Annotation-level fields to keep (embeddings always kept)
    annotation_fields: Optional[List[str]] = None
    # Fields to promote from annotation to sample level (single annotation only)
    promote_annotations_to_sample_fields: Optional[List[str]] = None

    # Legacy fields (deprecated)
    # Unified field list - makes fields available at both sample and detection levels
    fields: Optional[List[str]] = None
    # Legacy: Attributes to promote to sample-level fields (visible in PRIMITIVES section)
    # (Deprecated - use 'fields' instead)
    promote_fields: Optional[List[str]] = None
    # Fields to exclude/remove from dataset
    exclude_fields: Optional[List[str]] = None


@dataclass
class VisualizeConfig:
    """Configuration for visualize command."""
    data_dir: Optional[str] = None
    dataset_name: str = "geospatial_dataset"
    compute_embeddings: bool = True
    compute_viz: bool = True
    data_dir_name: str = "data"
    labels_dir_name: str = "labels"
    qml_style: Optional[str] = None
    opacity: float = 0.5  # Label fill opacity (0.0 = transparent, 1.0 = fully filled)
    # Embedding mode: "seg_mask" for polygon-only, "image" for whole-tile, "both" for both
    # Also supports "bbox" for bounding box, or deprecated "detection"/"sample" for backwards compatibility
    embedding_mode: str = "seg_mask"
    # Aggregation method for pixel embeddings: "mean", "median", "trimmed_mean_10", "trimmed_mean_20", "max", "percentile_XX"
    aggregation_method: str = "median"
    # Sample-level fields to copy to each detection for embedding visualization
    embedding_fields: Optional[List[str]] = None
    # Dataset type: "COCODetectionDataset" or "FiftyOneImageClassificationDataset"
    dataset_type: str = "COCODetectionDataset"
    # Label types for COCODetectionDataset: ["detections", "segmentations"] or "segmentations"
    label_types: Optional[Any] = None  # Can be str or List[str]
    # Label field name for FiftyOne import (default: "categories")
    # When len(label_types) == 1: field name = label_field
    # When len(label_types) > 1: field names = label_field + "_detections", label_field + "_segmentations"
    label_field: str = "categories"
    # Whether to overwrite existing dataset
    overwrite: bool = False
    # Whether to persist dataset to disk
    persistent: bool = True
    # Maximum samples to load (for testing)
    max_samples: Optional[int] = None
    # Whether to randomize sample order
    randomize: bool = False


@dataclass
class ExtractConfig:
    """Configuration for extract command - enriches polygons with metadata."""
    input: Optional[str] = None
    output: Optional[str] = None
    # Raster sources
    dtm: Optional[str] = None
    twi: Optional[str] = None
    # Administrative boundaries
    kommuner: Optional[str] = None
    fylker: Optional[str] = None
    # Biogeographic zones
    bioklimatiske_soner: Optional[str] = None
    bioklimatiske_seksjoner: Optional[str] = None
    bioklimatiske_soner_seksjoner: Optional[str] = None
    # Data provenance (mosaic footprints)
    rgb_mosaic: Optional[str] = None
    dtm_mosaic: Optional[str] = None


@dataclass
class PrepareImageClassificationConfig:
    """Configuration for prepare-image-classification command."""
    rgb: str  # RGB mosaic path (required)
    ae: str   # AlphaEarth mosaic path (required)
    output: str  # Output directory (required)
    tile_size: int = 512  # Tile size in pixels (512, 1024, 2048, 4096)
    aoi: Optional[str] = None  # Optional AOI shapefile/GeoPackage
    max_samples: Optional[int] = None  # Maximum number of tiles to generate
    sampling_strategy: str = "random"  # "random" or "grid"
    seed: int = 42  # Random seed for reproducible sampling
    n_workers: int = 8  # Number of parallel workers for tile processing

    # Metadata sources (rasters)
    dtm: Optional[str] = None  # Digital Terrain Model
    twi: Optional[str] = None  # Topographic Wetness Index

    # Metadata sources (vectors)
    kommuner: Optional[str] = None  # Municipality boundaries
    fylker: Optional[str] = None  # County boundaries
    bioklimatiske_soner: Optional[str] = None  # Bioclimatic zones
    bioklimatiske_seksjoner: Optional[str] = None  # Bioclimatic sections
    bioklimatiske_soner_seksjoner: Optional[str] = None  # Combined bioclimatic zones
    rgb_mosaic: Optional[str] = None  # RGB data provenance
    dtm_mosaic: Optional[str] = None  # DTM data provenance

    # Raster statistics to extract
    raster_stats: List[str] = field(default_factory=lambda: ["mean", "median", "min", "max"])

    # AlphaEarth embedding aggregation methods
    aggregation_methods: List[str] = field(default_factory=lambda: ["median", "mean"])


@dataclass
class GeographicSamplingConfig:
    """Configuration for geographic sampling (random tiles only)."""
    enabled: bool = False
    target_n_polygons: Optional[int] = None  # Stop when this many polygons collected
    seed: Optional[int] = None  # Random seed (if None, uses global seed)


@dataclass
class PreparePredictionsRasterConfig:
    """Configuration for prepare-predictions-raster command (raster-based)."""
    predictions_raster: Optional[str] = None  # Path to prediction raster (TIF)
    grid: Optional[str] = None  # Path to grid GeoPackage
    output: Optional[str] = None  # Output GeoPackage path

    # Class mapping
    csv_mapping: Optional[str] = None  # Path to CSV file (class_id, nin_kode, nin_hovedtyper) - REQUIRED

    # Target classes - can be a single class name (str) or list of class names
    target_classes: Optional[List[str]] = None  # e.g., ["Snøleie"] or ["Snøleie", "Rabbe"]

    selection_strategy: str = "top"  # top | bottom | random | all
    max_per_window: int = 50  # Maximum predictions per window (renamed from n_per_grid)

    # Area filtering
    min_area: Optional[float] = None  # Minimum polygon area in m2
    max_area: Optional[float] = None  # Maximum polygon area in m2

    # Raster processing parameters
    window_size: int = 1024  # Window size in pixels
    overlap: int = 512  # Window overlap in pixels (50%)

    # Grid configuration
    grid_id_col: str = "id"  # Column name for grid cell ID

    # Testing
    test_mode: bool = False  # If True, process only first 10 windows (deprecated, use n_windows)
    n_windows: Optional[int] = None  # If set, process only first N windows (overrides test_mode)

    # Geometry processing
    dissolve: bool = False  # Dissolve touching polygons of the same class

    # Probability aggregation
    prob_aggregation: str = "median"  # centroid | mean | median

    # Geographic sampling
    geographic_sampling: Optional[GeographicSamplingConfig] = None

    # Parallel processing
    n_workers: int = 8  # Number of parallel workers

    # Random seed
    seed: int = 42


@dataclass
class Config:
    """Main configuration container."""
    prepare_polygon: Optional[PreparePolygonConfig] = None
    prepare_predictions_raster: Optional[PreparePredictionsRasterConfig] = None
    prepare_image_classification: Optional[PrepareImageClassificationConfig] = None
    visualize: Optional[VisualizeConfig] = None
    metadata: Optional[MetadataConfig] = None
    fields: Optional[FieldsConfig] = None
    extract: Optional[ExtractConfig] = None

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from a YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f) or {}

        config = cls()

        # Parse prepare_polygon section
        if 'prepare_polygon' in data:
            config.prepare_polygon = PreparePolygonConfig(**data['prepare_polygon'])

        # Parse prepare_predictions_raster section
        if 'prepare_predictions_raster' in data:
            raster_data = data['prepare_predictions_raster'].copy()

            # Handle nested geographic_sampling config
            if 'geographic_sampling' in raster_data and raster_data['geographic_sampling']:
                geo_samp_data = raster_data['geographic_sampling'].copy()
                raster_data['geographic_sampling'] = GeographicSamplingConfig(**geo_samp_data)

            config.prepare_predictions_raster = PreparePredictionsRasterConfig(**raster_data)

        # Parse prepare_image_classification section
        if 'prepare_image_classification' in data:
            config.prepare_image_classification = PrepareImageClassificationConfig(**data['prepare_image_classification'])

        # Parse visualize section
        if 'visualize' in data:
            config.visualize = VisualizeConfig(**data['visualize'])

        # Parse metadata section
        if 'metadata' in data:
            config.metadata = MetadataConfig(**data['metadata'])

        # Parse fields section
        if 'fields' in data:
            config.fields = FieldsConfig(**data['fields'])

        # Parse extract section
        if 'extract' in data:
            config.extract = ExtractConfig(**data['extract'])

        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        result = {}
        if self.prepare_polygon:
            result['prepare_polygon'] = {k: v for k, v in self.prepare_polygon.__dict__.items() if v is not None}
        if self.visualize:
            result['visualize'] = {k: v for k, v in self.visualize.__dict__.items() if v is not None}
        if self.metadata:
            result['metadata'] = {k: v for k, v in self.metadata.__dict__.items() if v is not None}
        return result


def filter_columns(
    columns: List[str],
    include_columns: Optional[List[str]] = None,
    exclude_columns: Optional[List[str]] = None,
    always_exclude: Optional[List[str]] = None
) -> List[str]:
    """
    Filter a list of columns based on include/exclude lists.

    Args:
        columns: List of available column names
        include_columns: If specified, only include these columns
        exclude_columns: Columns to exclude
        always_exclude: Columns that are always excluded (e.g., geometry)

    Returns:
        Filtered list of column names
    """
    always_exclude = always_exclude or []
    exclude_columns = exclude_columns or []

    # Start with all columns or only included ones
    if include_columns:
        result = [c for c in columns if c in include_columns]
    else:
        result = list(columns)

    # Apply exclusions
    all_excluded = set(always_exclude) | set(exclude_columns)
    result = [c for c in result if c not in all_excluded]

    return result


def load_config(config_path: Optional[str]) -> Optional[Config]:
    """Load config from path if provided."""
    if config_path and Path(config_path).exists():
        return Config.from_yaml(config_path)
    return None


def infer_field_types_from_json(json_path: Path) -> Dict[str, Any]:
    """
    Infer FiftyOne field types from COCO JSON file.

    This reads the first annotation and image from the JSON file to determine
    the appropriate FiftyOne field type for each custom attribute.

    Args:
        json_path: Path to the COCO JSON file (instances.json)

    Returns:
        Dictionary mapping field names to FiftyOne field types
    """
    import json
    import fiftyone as fo

    field_types = {}

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)

        # Infer types from annotations (detection-level fields)
        if data.get("annotations") and len(data["annotations"]) > 0:
            first_ann = data["annotations"][0]

            # Standard COCO fields to skip
            skip_fields = {
                "id", "image_id", "category_id", "bbox",
                "segmentation", "area", "iscrowd"
            }

            for key, value in first_ann.items():
                if key in skip_fields:
                    continue

                # Special handling for embedding fields
                if "embedding" in key and isinstance(value, list):
                    # Embeddings are stored as lists of floats
                    field_types[key] = fo.ListField
                    continue

                # Infer type from value
                if isinstance(value, bool):
                    field_types[key] = fo.BooleanField
                elif isinstance(value, int):
                    field_types[key] = fo.IntField
                elif isinstance(value, float):
                    field_types[key] = fo.FloatField
                elif isinstance(value, str):
                    field_types[key] = fo.StringField
                elif isinstance(value, list):
                    # Check the first element to determine list content
                    if value and isinstance(value[0], (int, float)):
                        field_types[key] = fo.ListField
                    else:
                        field_types[key] = fo.ListField

        # Infer types from images (sample-level fields)
        if data.get("images") and len(data["images"]) > 0:
            first_img = data["images"][0]

            # Standard COCO image fields to skip
            skip_img_fields = {
                "id", "width", "height", "file_name",
                "license", "flickr_url", "coco_url", "date_captured"
            }

            for key, value in first_img.items():
                if key in skip_img_fields or key in field_types:
                    continue

                # Special handling for embedding fields
                if "embedding" in key and isinstance(value, list):
                    field_types[key] = fo.ListField
                    continue

                # Infer type from value
                if isinstance(value, bool):
                    field_types[key] = fo.BooleanField
                elif isinstance(value, int):
                    field_types[key] = fo.IntField
                elif isinstance(value, float):
                    field_types[key] = fo.FloatField
                elif isinstance(value, str):
                    field_types[key] = fo.StringField
                elif isinstance(value, list):
                    field_types[key] = fo.ListField

    except Exception as e:
        print(f"Warning: Could not infer field types from JSON: {e}")
        # Return empty dict if inference fails
        return {}

    return field_types
