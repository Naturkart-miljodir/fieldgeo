"""
Utility function to load datasets with full configuration support.
This properly handles all configuration parameters from YAML files.
"""

from loguru import logger
from pathlib import Path
from typing import Optional, Dict, Any
import fiftyone as fo
from .config import load_config
from .loader import visualize, from_dir


def load_dataset_from_config(config_path: str, **overrides) -> fo.Dataset:
    """
    Load a FiftyOne dataset using configuration file with full parameter support.

    This function properly extracts all configuration parameters from the YAML file
    and passes them to the visualize or from_dir function.

    Args:
        config_path: Path to the configuration YAML file
        **overrides: Any parameters to override from the config

    Returns:
        FiftyOne Dataset object

    Example:
        ```python
        from fiftyone_tools.visualize_config import load_dataset_from_config

        # Load with all config parameters
        dataset = load_dataset_from_config("configs/test_image_classification_rasmark.yaml")

        # Or override specific parameters
        dataset = load_dataset_from_config(
            "configs/test_image_classification_rasmark.yaml",
            max_samples=100,
            compute_viz=False
        )
        ```
    """
    # Load configuration
    cfg = load_config(config_path)

    if not cfg:
        raise ValueError(f"Could not load configuration from {config_path}")

    # Extract visualization config
    viz_cfg = cfg.visualize if hasattr(cfg, 'visualize') else {}
    if hasattr(viz_cfg, '__dict__'):
        viz_cfg = viz_cfg.__dict__

    # Extract fields config
    fields_cfg = cfg.fields if hasattr(cfg, 'fields') else {}
    if hasattr(fields_cfg, '__dict__'):
        fields_cfg = fields_cfg.__dict__

    # Build parameters dictionary with all possible parameters
    params = {
        # Core parameters
        'data_dir': viz_cfg.get('data_dir'),
        'dataset_name': viz_cfg.get('dataset_name', 'geospatial_dataset'),
        'dataset_type': viz_cfg.get('dataset_type', 'COCODetectionDataset'),

        # Dataset loading parameters
        'label_types': viz_cfg.get('label_types'),
        'label_field': viz_cfg.get('label_field', 'categories'),
        'compute_viz': viz_cfg.get('compute_viz', True),
        'overwrite': viz_cfg.get('overwrite', False),
        'persistent': viz_cfg.get('persistent', True),
        'max_samples': viz_cfg.get('max_samples'),
        'randomize': viz_cfg.get('randomize', False),

        # Visualization parameters
        'opacity': viz_cfg.get('opacity', 0.5),

        # Field configuration
        'sample_fields': fields_cfg.get('sample_fields'),
        'annotation_fields': fields_cfg.get('annotation_fields'),
        'promote_annotations_to_sample_fields': fields_cfg.get('promote_annotations_to_sample_fields'),
    }

    # Apply any overrides
    params.update(overrides)

    # Validate required parameters
    if not params.get('data_dir'):
        raise ValueError("data_dir is required in configuration")

    # Log what we're doing
    logger.info(f"Loading dataset '{params['dataset_name']}' from {params['data_dir']}")
    logger.info(f"Dataset type: {params['dataset_type']}")

    if params.get('sample_fields'):
        logger.info(f"Sample fields filter: {params['sample_fields']}")
    if params.get('annotation_fields'):
        logger.info(f"Annotation fields filter: {params['annotation_fields']}")
    if params.get('promote_annotations_to_sample_fields'):
        logger.info(f"Fields to promote: {params['promote_annotations_to_sample_fields']}")

    # Call the visualize function with all parameters
    dataset = visualize(**params)

    return dataset


def load_dataset_from_config_simple(config_path: str, compute_viz: bool = True) -> fo.Dataset:
    """
    Simplified version that just loads or creates the dataset.

    Args:
        config_path: Path to configuration file
        compute_viz: Whether to compute visualizations

    Returns:
        FiftyOne Dataset object
    """
    cfg = load_config(config_path)

    viz = cfg.visualize if hasattr(cfg, 'visualize') else {}
    fields = cfg.fields if hasattr(cfg, 'fields') else {}

    # Convert to dict if needed
    if hasattr(viz, '__dict__'):
        viz = viz.__dict__
    if hasattr(fields, '__dict__'):
        fields = fields.__dict__

    dataset_name = viz.get('dataset_name', 'geospatial_dataset')

    # Check if dataset already exists
    if fo.dataset_exists(dataset_name):
        logger.info(f"Loading existing dataset: {dataset_name}")
        return fo.load_dataset(dataset_name)

    # Create new dataset with full configuration
    return load_dataset_from_config(config_path, compute_viz=compute_viz)


def extract_config_parameters(config_path: str) -> Dict[str, Any]:
    """
    Extract all parameters from a configuration file as a dictionary.

    This is useful for inspecting what parameters are available or
    for manually calling the visualize function.

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary with all configuration parameters
    """
    cfg = load_config(config_path)

    if not cfg:
        return {}

    # Extract all sections
    viz_cfg = cfg.visualize if hasattr(cfg, 'visualize') else {}
    fields_cfg = cfg.fields if hasattr(cfg, 'fields') else {}

    # Convert to dict if needed
    if hasattr(viz_cfg, '__dict__'):
        viz_cfg = viz_cfg.__dict__
    if hasattr(fields_cfg, '__dict__'):
        fields_cfg = fields_cfg.__dict__

    return {
        'visualize': viz_cfg,
        'fields': fields_cfg,
        'config_path': config_path
    }