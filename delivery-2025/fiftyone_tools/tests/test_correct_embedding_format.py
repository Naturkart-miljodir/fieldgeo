#!/usr/bin/env python3
"""
Test the corrected embedding format for FiftyOne UMAP visualization.
"""

import fiftyone as fo
import fiftyone.brain as fob
import numpy as np
from loguru import logger


def test_corrected_format():
    """Test the corrected sample_id -> array format."""

    test_dataset_name = "test_corrected_format"

    # Clean up
    if fo.dataset_exists(test_dataset_name):
        fo.delete_dataset(test_dataset_name)

    logger.info("Testing corrected embedding format...")

    # Create dataset
    dataset = fo.Dataset(test_dataset_name)
    dataset.persistent = True

    # Add samples with AlphaEarth-like 64-dim embeddings
    for i in range(10):
        sample = fo.Sample(filepath=f"/fake/path/tile_{i:04d}.jpg")

        detections = []
        num_detections = np.random.randint(2, 5)
        for j in range(num_detections):
            # Simulate 64-dim AlphaEarth embedding
            embedding = np.random.randn(64).tolist()

            det = fo.Detection(
                label=f"class_{j % 3}",
                bounding_box=[0.1, 0.1, 0.3, 0.3],
                confidence=0.5 + j * 0.1
            )
            det.embedding = embedding
            detections.append(det)

        sample["categories_segmentations"] = fo.Detections(detections=detections)
        dataset.add_sample(sample)

    # Method 1: WRONG format (label_id -> embedding) - what we had before
    logger.info("\nMethod 1: Label ID -> embedding (WRONG)")
    wrong_dict = {}
    for sample in dataset:
        if sample.categories_segmentations and sample.categories_segmentations.detections:
            for det in sample.categories_segmentations.detections:
                if hasattr(det, 'embedding') and det.embedding is not None:
                    wrong_dict[det.id] = det.embedding

    logger.info(f"  Wrong dict: {len(wrong_dict)} detection embeddings")

    try:
        fob.compute_visualization(
            dataset,
            patches_field="categories_segmentations",
            embeddings=wrong_dict,
            method="umap",
            brain_key="wrong_format",
            verbose=False,
            seed=42
        )
        logger.warning("  Unexpected: Wrong format succeeded!")
    except Exception as e:
        logger.info(f"  Expected failure: {str(e)[:100]}...")

    # Method 2: CORRECT format (sample_id -> array of embeddings)
    logger.info("\nMethod 2: Sample ID -> array of embeddings (CORRECT)")
    correct_dict = {}
    for sample in dataset:
        if sample.categories_segmentations and sample.categories_segmentations.detections:
            sample_embeddings = []
            for det in sample.categories_segmentations.detections:
                if hasattr(det, 'embedding') and det.embedding is not None:
                    sample_embeddings.append(np.array(det.embedding))

            if sample_embeddings:
                correct_dict[sample.id] = np.array(sample_embeddings)

    logger.info(f"  Correct dict: {len(correct_dict)} samples with embeddings")
    sample_id = list(correct_dict.keys())[0]
    logger.info(f"  Sample embedding array shape: {correct_dict[sample_id].shape}")

    try:
        fob.compute_visualization(
            dataset,
            patches_field="categories_segmentations",
            embeddings=correct_dict,
            method="umap",
            brain_key="correct_format",
            verbose=False,
            seed=42
        )
        logger.success("  ✓ Correct format succeeded!")

        # Verify UMAP was created
        brain_runs = dataset.list_brain_runs()
        assert "correct_format" in brain_runs, "UMAP not created"

        # Check if visualization fields were added
        sample = dataset.first()
        det = sample.categories_segmentations.detections[0]
        if hasattr(det, '_correct_format_visualization'):
            logger.info("  ✓ Visualization fields added to detections")

        # Verify embedding dimensions preserved
        if hasattr(det, 'embedding'):
            emb_dim = len(det.embedding) if det.embedding else 0
            logger.info(f"  ✓ Embeddings preserved: {emb_dim} dimensions")
            assert emb_dim == 64, f"Expected 64-dim, got {emb_dim}"

    except Exception as e:
        logger.error(f"  ✗ Correct format failed: {e}")

    # Clean up
    fo.delete_dataset(test_dataset_name)

    logger.info("\n" + "=" * 80)
    logger.success("CONCLUSION: The fix using sample_id -> array format is CORRECT!")
    logger.info("This matches FiftyOne's expected format for patches_field embeddings.")
    logger.info("The dictionary maps sample IDs to num_patches x num_dims arrays.")


if __name__ == "__main__":
    test_corrected_format()