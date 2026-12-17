#!/usr/bin/env python3
"""
Example of how to load FiftyOne datasets from configuration files in Python/Jupyter.

This demonstrates the correct way to load datasets with all configuration parameters,
matching the behavior of the CLI command.
"""

import fiftyone as fo
from fiftyone_tools.config import load_config
from fiftyone_tools.loader import visualize, from_dir
from fiftyone_tools.visualize_config import (
    load_dataset_from_config,
    load_dataset_from_config_simple,
    extract_config_parameters
)

# Method 1: Using the new helper function (RECOMMENDED)
# This automatically extracts all parameters from the config file
def method1_helper_function():
    """Recommended approach using the helper function."""
    print("Method 1: Using helper function")
    print("-" * 40)

    # Load dataset with all configuration parameters
    dataset = load_dataset_from_config("configs/test_image_classification_rasmark.yaml")

    # Launch the app
    session = fo.launch_app(dataset, auto=False)
    print(f"Dataset loaded: {dataset.name}")
    print(f"Number of samples: {len(dataset)}")

    return dataset, session


# Method 2: Manual configuration extraction
# This shows how to manually extract and pass all parameters
def method2_manual_extraction():
    """Manual approach for full control over parameters."""
    print("Method 2: Manual extraction")
    print("-" * 40)

    # Load configuration
    config = load_config("configs/test_image_classification_rasmark.yaml")

    # Extract visualization config
    viz = config.visualize
    fields = config.fields if hasattr(config, 'fields') else None

    # Call visualize with ALL parameters from config
    dataset = visualize(
        data_dir=viz.data_dir,
        dataset_name=viz.dataset_name,
        dataset_type=viz.get('dataset_type', 'COCODetectionDataset'),
        label_types=viz.get('label_types'),
        label_field=viz.get('label_field', 'categories'),
        compute_viz=viz.get('compute_viz', True),
        overwrite=viz.get('overwrite', False),
        persistent=viz.get('persistent', True),
        max_samples=viz.get('max_samples'),
        opacity=viz.get('opacity', 0.5),
        sample_fields=fields.sample_fields if fields else None,
        annotation_fields=fields.annotation_fields if fields else None,
        promote_annotations_to_sample_fields=fields.promote_annotations_to_sample_fields if fields else None,
        randomize=viz.get('randomize', False)
    )

    # Launch the app
    session = fo.launch_app(dataset, auto=False)
    print(f"Dataset loaded: {dataset.name}")
    print(f"Number of samples: {len(dataset)}")

    return dataset, session


# Method 3: Using from_dir directly (lower level)
# This is what visualize calls internally
def method3_from_dir():
    """Lower level approach using from_dir directly."""
    print("Method 3: Using from_dir")
    print("-" * 40)

    # Load configuration
    config = load_config("configs/test_image_classification_rasmark.yaml")
    viz = config.visualize
    fields = config.fields if hasattr(config, 'fields') else None

    # Check if dataset exists
    dataset_name = viz.dataset_name
    if fo.dataset_exists(dataset_name):
        print(f"Dataset {dataset_name} already exists, loading...")
        dataset = fo.load_dataset(dataset_name)
    else:
        print(f"Creating new dataset {dataset_name}...")
        # Use from_dir with proper parameters
        dataset = from_dir(
            data_path=viz.data_dir,
            dataset_name=dataset_name,
            dataset_type=viz.get('dataset_type', 'FiftyOneImageClassificationDataset'),
            label_types=viz.get('label_types'),
            label_field=viz.get('label_field', 'categories'),
            overwrite=False,
            persistent=True,
            max_samples=viz.get('max_samples'),
            sample_fields=fields.sample_fields if fields else None,
            annotation_fields=fields.annotation_fields if fields else None,
            promote_annotations_to_sample_fields=fields.promote_annotations_to_sample_fields if fields else None,
            randomize=viz.get('randomize', False)
        )

    # Launch the app
    session = fo.launch_app(dataset, auto=False)
    print(f"Dataset loaded: {dataset.name}")
    print(f"Number of samples: {len(dataset)}")

    return dataset, session


# Method 4: Inspect configuration parameters
def method4_inspect_config():
    """Inspect what parameters are available in the configuration."""
    print("Method 4: Inspect configuration")
    print("-" * 40)

    params = extract_config_parameters("configs/test_image_classification_rasmark.yaml")

    print("Visualization parameters:")
    for key, value in params['visualize'].items():
        print(f"  {key}: {value}")

    print("\nField configuration:")
    for key, value in params['fields'].items():
        if isinstance(value, list) and len(value) > 3:
            print(f"  {key}: [{value[0]}, {value[1]}, ... ({len(value)} items)]")
        else:
            print(f"  {key}: {value}")

    return params


# For Jupyter notebook usage
if __name__ == "__main__":
    print("FiftyOne Dataset Loading Examples")
    print("=" * 50)
    print()

    # Choose which method to demonstrate
    # Uncomment the one you want to use

    # Method 1 (RECOMMENDED)
    dataset, session = method1_helper_function()

    # Method 2
    # dataset, session = method2_manual_extraction()

    # Method 3
    # dataset, session = method3_from_dir()

    # Method 4 (just inspect, don't load)
    # params = method4_inspect_config()

    print("\nDataset is ready for use!")
    print("The FiftyOne app should be running in your browser.")