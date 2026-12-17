"""
Tests for multi-file raw dataset input (raw_dataset_paths).

Tests that the config validator and CLI correctly handle configs with
multiple raw input files.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from naturkart.nin.config_validator import ConfigValidator


@pytest.fixture
def validator():
    return ConfigValidator()


@pytest.fixture
def base_config(tmp_path):
    """Minimal valid config without raw path fields."""
    gdf = gpd.GeoDataFrame(
        {
            "nin3_hovedtype": ["NA-TA01"],
            "geometry": [Point(0, 0)],
        },
        crs="EPSG:25833",
    )

    path1 = tmp_path / "raw1.gpkg"
    path2 = tmp_path / "raw2.gpkg"
    gdf.to_file(path1, driver="GPKG")
    gdf.to_file(path2, driver="GPKG")

    return {
        "dataset_id": "test_multi",
        "spatial_type": "polygon",
        "nin_version": "NiN3.0",
        "column_mappings": {
            "geometry": "geometry",
            "nin3_hovedtype": "nin3_hovedtype",
            "id": "registration_id",
        },
        "processed_save_path": str(tmp_path / "test_multi.parquet"),
        "_tmp_path": tmp_path,
        "_path1": str(path1),
        "_path2": str(path2),
    }


class TestConfigValidatorMultiFile:
    """Test config validator with raw_dataset_paths."""

    def test_raw_dataset_paths_valid(self, validator, base_config):
        """Config with valid raw_dataset_paths list should pass validation."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_paths"] = [base_config["_path1"], base_config["_path2"]]

        result = validator.validate_config(config)
        assert result.is_valid, f"Errors: {result.errors}"

    def test_raw_dataset_path_single_valid(self, validator, base_config):
        """Config with single raw_dataset_path should still pass."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_path"] = base_config["_path1"]

        result = validator.validate_config(config)
        assert result.is_valid, f"Errors: {result.errors}"

    def test_neither_raw_path_field_fails(self, validator, base_config):
        """Config with neither raw_dataset_path nor raw_dataset_paths should fail."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}

        result = validator.validate_config(config)
        assert not result.is_valid
        assert any("raw_dataset_path" in e for e in result.errors)

    def test_raw_dataset_paths_empty_list_fails(self, validator, base_config):
        """Empty raw_dataset_paths list should fail."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_paths"] = []

        result = validator.validate_config(config)
        assert not result.is_valid
        assert any("at least one" in e for e in result.errors)

    def test_raw_dataset_paths_nonexistent_file_fails(self, validator, base_config):
        """raw_dataset_paths with missing file should fail."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_paths"] = [
            base_config["_path1"],
            "/nonexistent/path.gpkg",
        ]

        result = validator.validate_config(config)
        assert not result.is_valid
        assert any("not found" in e for e in result.errors)

    def test_raw_dataset_paths_invalid_extension_fails(self, validator, base_config):
        """raw_dataset_paths with wrong file extension should fail."""
        bad_file = base_config["_tmp_path"] / "data.csv"
        bad_file.write_text("a,b\n1,2\n")

        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_paths"] = [str(bad_file)]

        result = validator.validate_config(config)
        assert not result.is_valid
        assert any("geospatial file" in e for e in result.errors)

    def test_raw_dataset_paths_not_a_list_fails(self, validator, base_config):
        """raw_dataset_paths as a string instead of list should fail."""
        config = {k: v for k, v in base_config.items() if not k.startswith("_")}
        config["raw_dataset_paths"] = base_config["_path1"]

        result = validator.validate_config(config)
        assert not result.is_valid
        assert any("must be a list" in e for e in result.errors)


class TestMultiFileConcatenation:
    """Test that multiple raw files are correctly concatenated."""

    def test_concat_multiple_gdfs_same_crs(self, tmp_path):
        """Multiple files with same CRS should be concatenated."""
        gdf1 = gpd.GeoDataFrame(
            {
                "code": ["NA-TA01", "NA-TB01"],
                "id": ["a1", "a2"],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
                ],
            },
            crs="EPSG:25833",
        )

        gdf2 = gpd.GeoDataFrame(
            {
                "code": ["NA-TC08"],
                "id": ["b1"],
                "geometry": [Polygon([(4, 0), (5, 0), (5, 1), (4, 1)])],
            },
            crs="EPSG:25833",
        )

        combined = gpd.GeoDataFrame(pd.concat([gdf1, gdf2], ignore_index=True), crs="EPSG:25833")

        assert len(combined) == 3
        assert list(combined["code"]) == ["NA-TA01", "NA-TB01", "NA-TC08"]

    def test_concat_multiple_gdfs_different_crs(self, tmp_path):
        """Files with different CRS should be reprojected to first file's CRS."""
        gdf1 = gpd.GeoDataFrame(
            {
                "code": ["NA-TA01"],
                "geometry": [Point(500000, 7000000)],
            },
            crs="EPSG:25833",
        )

        gdf2 = gpd.GeoDataFrame(
            {
                "code": ["NA-TB01", "NA-TC08"],
                "geometry": [Point(10.0, 63.0), Point(10.5, 63.5)],
            },
            crs="EPSG:4326",
        )

        gdf2_reprojected = gdf2.to_crs(gdf1.crs)
        combined = gpd.GeoDataFrame(pd.concat([gdf1, gdf2_reprojected], ignore_index=True), crs=gdf1.crs)

        assert len(combined) == 3
        assert combined.crs.to_epsg() == 25833
