"""Unit tests for geopackage utility functions."""

from datetime import datetime
from pathlib import Path
import tempfile
from unittest.mock import Mock
from unittest.mock import patch

import geopandas as gpd
import pytest
from shapely.geometry import box

from cdse_download.conversion.utils.file_handling import save_gpkg
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.utils.geopackage import create_bounding_box_from_geopackage
from cdse_download.utils.geopackage import extract_bounds_from_geopackage
from cdse_download.utils.geopackage import save_search_results_to_geopackage
from cdse_download.utils.geopackage import validate_geopackage


class TestExtractBoundsFromGeopackage:
    """Tests for extract_bounds_from_geopackage function."""

    def test_extract_bounds_from_valid_geopackage(self) -> None:
        """Test extracting bounds from a valid geopackage."""
        # Create test data
        geometry = [
            box(10.0, 59.0, 11.0, 60.0),
            box(10.5, 59.5, 11.5, 60.5),
        ]
        gdf = gpd.GeoDataFrame({"id": [1, 2]}, geometry=geometry, crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                bbox = extract_bounds_from_geopackage(tmp_path)

                assert isinstance(bbox, BoundingBox)
                assert bbox.west == 10.0
                assert bbox.south == 59.0
                assert bbox.east == 11.5
                assert bbox.north == 60.5
                assert bbox.crs == "EPSG:4326"
            finally:
                tmp_path.unlink()

    def test_extract_bounds_with_reprojection(self) -> None:
        """Test extracting bounds with CRS reprojection."""
        # Create test data in UTM
        geometry = [box(300000, 6500000, 301000, 6501000)]
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=geometry, crs="EPSG:32633")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                bbox = extract_bounds_from_geopackage(tmp_path)

                assert isinstance(bbox, BoundingBox)
                assert bbox.crs == "EPSG:4326"
                # Should be reprojected to WGS84
                assert abs(bbox.west - 11.5) < 1.0  # Approximate
                assert abs(bbox.south - 58.5) < 1.0  # Approximate
            finally:
                tmp_path.unlink()

    def test_extract_bounds_file_not_found(self) -> None:
        """Test error when geopackage file doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Geopackage file not found"):
            extract_bounds_from_geopackage("nonexistent.gpkg")

    def test_extract_bounds_empty_geopackage(self) -> None:
        """Test error when geopackage is empty."""
        gdf = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                with pytest.raises(ValueError, match="Geopackage is empty"):
                    extract_bounds_from_geopackage(tmp_path)
            finally:
                tmp_path.unlink()

    def test_extract_bounds_no_geometry(self) -> None:
        """Test error when geopackage has no valid geometries."""
        gdf = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[None, None], crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                with pytest.raises(ValueError, match="No valid geometries found"):
                    extract_bounds_from_geopackage(tmp_path)
            finally:
                tmp_path.unlink()


class TestSaveSearchResultsToGeopackage:
    """Tests for save_search_results_to_geopackage function."""

    def create_test_product(self, product_id: str = "test_product") -> CDSEProduct:
        """Create a test CDSEProduct."""
        return CDSEProduct(
            id=product_id,
            collection="SENTINEL-2",
            title="Test Product",
            description="Test description",
            geometry={
                "type": "Polygon",
                "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
            },
            properties={
                "eo:cloud_cover": 15.5,
                "sat:orbit_state": "descending",
                "sat:relative_orbit": 123,
            },
            assets={},
            download_url="https://example.com/product.zip",
            file_size=1024000,
            checksum="abc123",
            processing_level="L2A",
            platform="SENTINEL-2A",
            instrument="MSI",
            product_type="S2MSI2A",
            sensing_time=datetime(2023, 6, 15, 12, 0, 0),
        )

    def test_save_search_results_success(self) -> None:
        """Test saving search results to geopackage."""
        products = [self.create_test_product("product_1")]

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)

            try:
                result_path = save_search_results_to_geopackage(
                    products=products,
                    output_path=tmp_path,
                    layer_name="test_results",
                )

                assert result_path == tmp_path
                assert tmp_path.exists()

                # Verify the saved data
                gdf = gpd.read_file(tmp_path, layer="test_results")
                assert len(gdf) == 1
                assert gdf.iloc[0]["product_id"] == "product_1"
                assert gdf.iloc[0]["collection"] == "SENTINEL-2"
                assert gdf.iloc[0]["cloud_cover"] == 15.5
                assert gdf.iloc[0]["orbit_direction"] == "descending"
                assert gdf.iloc[0]["relative_orbit"] == 123
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    def test_save_search_results_multiple_products(self) -> None:
        """Test saving multiple products to geopackage."""
        products = [
            self.create_test_product("product_1"),
            self.create_test_product("product_2"),
        ]

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)

            try:
                save_search_results_to_geopackage(
                    products=products,
                    output_path=tmp_path,
                )

                # Verify the saved data
                gdf = gpd.read_file(tmp_path)
                assert len(gdf) == 2
                assert set(gdf["product_id"]) == {"product_1", "product_2"}
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

    def test_save_search_results_empty_list(self) -> None:
        """Test error when trying to save empty product list."""
        with pytest.raises(ValueError, match="Products list is empty"):
            save_search_results_to_geopackage([], "output.gpkg")

    def test_save_search_results_no_geometry(self) -> None:
        """Test handling products with no geometry."""
        product = self.create_test_product()
        product.geometry = None

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)

            try:
                save_search_results_to_geopackage([product], tmp_path)

                # Should still save with default geometry
                gdf = gpd.read_file(tmp_path)
                assert len(gdf) == 1
                assert gdf.geometry.iloc[0] is not None
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()


class TestCreateBoundingBoxFromGeopackage:
    """Tests for create_bounding_box_from_geopackage function."""

    def test_create_bounding_box_success(self) -> None:
        """Test creating bounding box from geopackage."""
        geometry = [box(10.0, 59.0, 11.0, 60.0)]
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=geometry, crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                bbox = create_bounding_box_from_geopackage(tmp_path)

                assert isinstance(bbox, BoundingBox)
                assert bbox.west == 10.0
                assert bbox.south == 59.0
                assert bbox.east == 11.0
                assert bbox.north == 60.0
            finally:
                tmp_path.unlink()


class TestValidateGeopackage:
    """Tests for validate_geopackage function."""

    def test_validate_valid_geopackage(self) -> None:
        """Test validating a valid geopackage."""
        geometry = [box(10.0, 59.0, 11.0, 60.0)]
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=geometry, crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                assert validate_geopackage(tmp_path) is True
            finally:
                tmp_path.unlink()

    def test_validate_nonexistent_file(self) -> None:
        """Test validating nonexistent file."""
        assert validate_geopackage("nonexistent.gpkg") is False

    def test_validate_empty_geopackage(self) -> None:
        """Test validating empty geopackage."""
        gdf = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                assert validate_geopackage(tmp_path) is False
            finally:
                tmp_path.unlink()

    def test_validate_invalid_file(self) -> None:
        """Test validating invalid file."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(b"Not a geopackage")

            try:
                assert validate_geopackage(tmp_path) is False
            finally:
                tmp_path.unlink()


class TestBoundingBoxFromGeopackage:
    """Tests for BoundingBox.from_geopackage class method."""

    def test_from_geopackage_success(self) -> None:
        """Test creating BoundingBox from geopackage."""
        geometry = [box(10.0, 59.0, 11.0, 60.0)]
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=geometry, crs="EPSG:4326")

        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            save_gpkg(gdf, tmp_path)

            try:
                bbox = BoundingBox.from_geopackage(str(tmp_path))

                assert isinstance(bbox, BoundingBox)
                assert bbox.west == 10.0
                assert bbox.south == 59.0
                assert bbox.east == 11.0
                assert bbox.north == 60.0
                assert bbox.crs == "EPSG:4326"
            finally:
                tmp_path.unlink()

    @patch("cdse_download.utils.geopackage.extract_bounds_from_geopackage")
    def test_from_geopackage_import_error(self, mock_extract: Mock) -> None:
        """Test ImportError handling in from_geopackage."""
        mock_extract.side_effect = ImportError("geopandas not available")

        with pytest.raises(ImportError, match="Geopackage support requires geopandas"):
            BoundingBox.from_geopackage("test.gpkg")
