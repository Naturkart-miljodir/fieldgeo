"""Demonstration of using dynamic=True parameter to auto-register fields during import."""

import fiftyone as fo
from pathlib import Path
from loguru import logger


def from_dir_with_dynamic(
    data_path: Path,
    dataset_name: str,
    overwrite: bool = False,
    persistent: bool = True,
    field_name: str = "categories_segmentations",
) -> fo.Dataset:
    """
    Load dataset from directory with automatic dynamic field registration.

    This version uses dynamic=True to automatically register all custom
    fields from COCO JSON during import, eliminating the need for a
    separate registration step.

    Args:
        data_path: Path to data directory with images and annotations.json
        dataset_name: Name for the FiftyOne dataset
        overwrite: If True, delete existing dataset with same name
        persistent: If True, dataset persists after session ends
        field_name: Name of detection field (auto-detected from COCO)

    Returns:
        FiftyOne dataset with all fields registered
    """
    # Handle existing dataset
    if fo.dataset_exists(dataset_name):
        if overwrite:
            logger.info(f"Deleting existing dataset: {dataset_name}")
            fo.delete_dataset(dataset_name)
        else:
            logger.info(f"Loading existing dataset: {dataset_name}")
            return fo.load_dataset(dataset_name)

    # Create new dataset
    logger.info(f"Creating new dataset: {dataset_name}")
    dataset = fo.Dataset(name=dataset_name, persistent=persistent)

    # Import COCO annotations WITH dynamic=True
    # This automatically registers all custom fields in the schema!
    logger.info("Importing COCO annotations with dynamic field registration...")

    images_dir = data_path / "images"
    labels_path = data_path / "annotations.json"

    # The key parameter: dynamic=True
    dataset.add_dir(
        dataset_dir=str(images_dir),
        dataset_type=fo.types.COCODetectionDataset,
        labels_path=str(labels_path),
        label_field=field_name,  # Will be auto-determined from COCO
        dynamic=True,  # ✨ THE MAGIC PARAMETER! ✨
    )

    logger.info(f"✓ Dataset '{dataset_name}' loaded with {len(dataset)} samples")

    # Verify fields are registered (not dynamic)
    dynamic_fields = dataset.get_dynamic_field_schema()
    schema_fields = dataset.get_field_schema(flat=True)

    # Count detection fields
    detection_schema_fields = [
        f for f in schema_fields
        if f.startswith(f"{field_name}.detections.") and not f.endswith(".detections")
    ]

    logger.info(f"✓ Registered {len(detection_schema_fields)} detection fields in schema")
    logger.info(f"  Remaining dynamic fields: {len(dynamic_fields)}")

    return dataset


def compare_approaches():
    """Compare the three approaches to handling dynamic fields."""

    print("\n" + "=" * 70)
    print("COMPARISON OF APPROACHES TO DYNAMIC FIELD REGISTRATION")
    print("=" * 70)

    print("\n1. ORIGINAL APPROACH (Complex)")
    print("   - Import with add_dir()")
    print("   - Iterate through samples to find fields")
    print("   - Manually register each field")
    print("   - ~145 lines of code")
    print("   - Risk of missing fields")

    print("\n2. SIMPLIFIED APPROACH (Using get_dynamic_field_schema)")
    print("   - Import with add_dir()")
    print("   - Call get_dynamic_field_schema() to find ALL fields")
    print("   - Register all at once")
    print("   - ~100 lines of code")
    print("   - More robust")

    print("\n3. BEST APPROACH (Using dynamic=True)")
    print("   - Import with add_dir(dynamic=True)")
    print("   - Fields automatically registered during import!")
    print("   - No separate registration step needed")
    print("   - ~10 lines of code for the import")
    print("   - Simplest and most reliable")

    print("\n" + "=" * 70)
    print("KEY INSIGHT:")
    print("  add_dir(..., dynamic=True) handles everything automatically!")
    print("  No need for separate register_dynamic_fields() function!")
    print("=" * 70)


def test_dynamic_import():
    """Test the dynamic=True import approach."""

    from pathlib import Path

    # Test parameters
    data_path = Path("experiments/test_rasmark_v2")
    dataset_name = "test_dynamic_import"

    # Clean up any existing test dataset
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    print(f"\nTesting dynamic=True import with dataset: {dataset_name}")
    print("-" * 50)

    # Create dataset with dynamic=True
    dataset = from_dir_with_dynamic(
        data_path=data_path,
        dataset_name=dataset_name,
        overwrite=True,
        persistent=False
    )

    # Check specific fields
    test_fields = [
        "categories_segmentations.detections.confidence_1",
        "categories_segmentations.detections.elevation_mean",
        "categories_segmentations.detections.fylke"
    ]

    print("\nVerifying fields are in schema (not dynamic):")
    for field_path in test_fields:
        if dataset.has_sample_field(field_path):
            print(f"  ✓ {field_path}")
        else:
            print(f"  ✗ {field_path} - NOT FOUND")

    # Clean up test dataset
    fo.delete_dataset(dataset_name)
    print("\n✓ Test completed and cleaned up")


if __name__ == "__main__":
    compare_approaches()
    # Uncomment to run the test:
    # test_dynamic_import()