#!/usr/bin/env python3
"""Test that add_image_metadata_from_coco function works in loader.py."""

import json
import fiftyone as fo
from loguru import logger
import tempfile
import shutil
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, '/home/nils/GIT/test/fiftyone_test')
from fiftyone_tools.loader import add_image_metadata_from_coco


def test_add_image_metadata_integration():
    """Test that custom image-level metadata is added with add_image_metadata_from_coco."""

    # Load existing COCO JSON
    with open("experiments/test_rasmark_v2/instances.json", "r") as f:
        coco_data = json.load(f)

    # Add CUSTOM fields to images (not annotations!)
    for i, img in enumerate(coco_data["images"][:10]):  # Test with first 10
        # Add various custom fields
        img["file_name_field"] = f"file_{img['id']}"  # Custom file identifier
        img["acquisition_date"] = "2024-01-15"
        img["sensor_type"] = "RGB"
        img["processing_version"] = 1.5
        img["quality_score"] = 0.85 + i * 0.01
        img["mission_id"] = f"MISSION_{i % 3}"
        img["has_clouds"] = (i % 2 == 0)
        img["custom_notes"] = f"Image {img['id']} notes"

    # Save modified JSON to temp location
    temp_dir = Path(tempfile.mkdtemp())
    temp_json = temp_dir / "test_image_metadata.json"

    with open(temp_json, "w") as f:
        json.dump(coco_data, f)

    logger.info(f"Created test JSON with custom image fields at: {temp_json}")

    # Create test dataset with dynamic=True (will NOT import image fields)
    dataset_name = "test_image_metadata_loader"
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    dataset = fo.Dataset(name=dataset_name, persistent=False)

    logger.info("Importing COCO with dynamic=True...")
    dataset.add_dir(
        dataset_type=fo.types.COCODetectionDataset,
        labels_path=str(temp_json),
        data_path="experiments/test_rasmark_v2/data",
        label_field="categories",
        dynamic=True  # This will import custom ANNOTATION fields, not image fields
    )

    logger.info(f"Imported {len(dataset)} samples")

    # Check that image fields are NOT present yet
    logger.info("\n" + "=" * 60)
    logger.info("BEFORE add_image_metadata_from_coco:")
    logger.info("=" * 60)

    sample = dataset.first()
    image_fields_to_check = [
        "file_name_field",
        "acquisition_date",
        "sensor_type",
        "processing_version",
        "quality_score",
        "mission_id",
        "has_clouds",
        "custom_notes"
    ]

    for field in image_fields_to_check:
        if hasattr(sample, field):
            logger.warning(f"  ✗ {field}: ALREADY EXISTS (unexpected!)")
        else:
            logger.info(f"  ✓ {field}: Not present (expected)")

    # Now use our function to add image metadata
    logger.info("\n" + "=" * 60)
    logger.info("CALLING add_image_metadata_from_coco()...")
    logger.info("=" * 60)

    updated_count = add_image_metadata_from_coco(
        dataset,
        str(temp_json),
        skip_existing_fields=True
    )

    # Verify fields are now present
    logger.info("\n" + "=" * 60)
    logger.info("AFTER add_image_metadata_from_coco:")
    logger.info("=" * 60)

    # Reload sample to get updated fields
    sample = dataset.first()
    success_count = 0

    for field in image_fields_to_check:
        if hasattr(sample, field):
            value = getattr(sample, field)
            logger.info(f"  ✓ {field}: {value}")
            success_count += 1
        else:
            logger.warning(f"  ✗ {field}: NOT FOUND")

    # Check schema registration
    logger.info("\n" + "=" * 60)
    logger.info("SCHEMA REGISTRATION CHECK:")
    logger.info("=" * 60)

    for field in image_fields_to_check:
        if dataset.has_sample_field(field):
            field_obj = dataset.get_field(field)
            logger.info(f"  ✓ {field}: Registered as {type(field_obj).__name__}")
        else:
            logger.warning(f"  ✗ {field}: Not in schema")

    # Final test result
    logger.info("\n" + "=" * 60)
    logger.info("TEST RESULT:")
    logger.info("=" * 60)

    if success_count == len(image_fields_to_check):
        logger.info("✅ SUCCESS: All custom image fields were added successfully!")
        logger.info(f"   - {updated_count} samples updated")
        logger.info(f"   - {success_count}/{len(image_fields_to_check)} fields verified")
        logger.info("   - Fields are now available for filtering/sorting in UI")
    else:
        logger.warning(f"⚠️  PARTIAL SUCCESS: {success_count}/{len(image_fields_to_check)} fields added")

    # Clean up
    shutil.rmtree(temp_dir)
    fo.delete_dataset(dataset_name)
    logger.info("\n✓ Test complete and cleaned up")

    return success_count == len(image_fields_to_check)


if __name__ == "__main__":
    success = test_add_image_metadata_integration()
    sys.exit(0 if success else 1)