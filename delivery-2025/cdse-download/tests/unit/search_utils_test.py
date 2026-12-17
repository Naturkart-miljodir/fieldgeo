"""Unit tests for search utility functions."""

from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.auth import CDSEAuth
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent
from cdse_download.utils.search import get_collection_handler
from cdse_download.utils.search import save_multiple_collections_to_geopackage
from cdse_download.utils.search import search_and_save_to_geopackage
from cdse_download.utils.search import search_by_area_and_time
from cdse_download.utils.search import search_multiple_collections


class TestGetCollectionHandler:
    """Tests for get_collection_handler function."""

    def test_get_sentinel_handler(self) -> None:
        """Test getting handler for Sentinel collections."""
        handler = get_collection_handler("SENTINEL-2")
        assert handler.__class__.__name__ == "Sentinel2Handler"

    def test_get_landsat_handler(self) -> None:
        """Test getting handler for Landsat collections."""
        handler = get_collection_handler("LANDSAT-8")
        assert handler.__class__.__name__ == "LandsatHandler"

    def test_get_handler_with_underscore(self) -> None:
        """Test getting handler with underscore in collection ID."""
        handler = get_collection_handler("SENTINEL_2")
        assert handler.__class__.__name__ == "Sentinel2Handler"

    def test_get_handler_lowercase(self) -> None:
        """Test getting handler with lowercase collection ID."""
        handler = get_collection_handler("sentinel-2")
        assert handler.__class__.__name__ == "Sentinel2Handler"

    def test_get_handler_prefix_inference(self) -> None:
        """Test getting handler by prefix inference."""
        handler = get_collection_handler("SENTINEL-6")
        assert handler.__class__.__name__ == "Sentinel2Handler"

        handler = get_collection_handler("LANDSAT-10")
        assert handler.__class__.__name__ == "LandsatHandler"

    def test_get_handler_unsupported_collection(self) -> None:
        """Test error for unsupported collection."""
        with pytest.raises(ValueError, match="Unsupported collection"):
            get_collection_handler("MODIS")

    def test_get_handler_with_auth(self) -> None:
        """Test getting handler with auth."""
        auth = CDSEAuth()
        handler = get_collection_handler("SENTINEL-2", auth=auth)
        assert handler.auth is auth


class TestSearchByAreaAndTime:
    """Tests for search_by_area_and_time function."""

    def create_test_product(self) -> CDSEProduct:
        """Create a test product."""
        return CDSEProduct(
            id="test_product",
            collection="SENTINEL-2",
            title="Test Product",
            description="Test description",
            geometry={},
            properties={},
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

    @patch("cdse_download.utils.search.get_collection_handler")
    def test_search_by_bbox(self, mock_get_handler: Mock) -> None:
        """Test search with bounding box."""
        mock_handler = Mock()
        mock_handler.search_products_sync.return_value = [self.create_test_product()]
        mock_get_handler.return_value = mock_handler

        bbox = BoundingBox(west=10.0, south=59.0, east=11.0, north=60.0)

        products = search_by_area_and_time(
            collection_id="SENTINEL-2",
            bbox=bbox,
            start_date=datetime(2023, 6, 1),
            end_date=datetime(2023, 6, 30),
        )

        assert len(products) == 1
        mock_handler.search_products_sync.assert_called_once()

        # Check the call arguments
        call_args = mock_handler.search_products_sync.call_args
        assert call_args[1]["bbox"] == bbox
        assert isinstance(call_args[1]["temporal_extent"], TemporalExtent)

    @patch("cdse_download.utils.search.get_collection_handler")
    @patch("cdse_download.models.types.BoundingBox.from_geopackage")
    def test_search_by_geopackage(
        self, mock_from_geopackage: Mock, mock_get_handler: Mock
    ) -> None:
        """Test search with geopackage."""
        mock_handler = Mock()
        mock_handler.search_products_sync.return_value = [self.create_test_product()]
        mock_get_handler.return_value = mock_handler

        bbox = BoundingBox(west=10.0, south=59.0, east=11.0, north=60.0)
        mock_from_geopackage.return_value = bbox

        products = search_by_area_and_time(
            collection_id="SENTINEL-2",
            geopackage_path="test.gpkg",
            start_date=datetime(2023, 6, 1),
            end_date=datetime(2023, 6, 30),
        )

        assert len(products) == 1
        mock_from_geopackage.assert_called_once_with("test.gpkg")
        mock_handler.search_products_sync.assert_called_once()

    @patch("cdse_download.utils.search.get_collection_handler")
    def test_search_with_temporal_extent(self, mock_get_handler: Mock) -> None:
        """Test search with temporal extent."""
        mock_handler = Mock()
        mock_handler.search_products_sync.return_value = [self.create_test_product()]
        mock_get_handler.return_value = mock_handler

        temporal_extent = TemporalExtent(
            start=datetime(2023, 6, 1),
            end=datetime(2023, 6, 30),
        )

        products = search_by_area_and_time(
            collection_id="SENTINEL-2",
            temporal_extent=temporal_extent,
        )

        assert len(products) == 1
        call_args = mock_handler.search_products_sync.call_args
        assert call_args[1]["temporal_extent"] == temporal_extent

    def test_search_incomplete_date_range(self) -> None:
        """Test error with incomplete date range."""
        with pytest.raises(
            ValueError, match="Both start_date and end_date must be provided"
        ):
            search_by_area_and_time(
                collection_id="SENTINEL-2",
                start_date=datetime(2023, 6, 1),
                # Missing end_date
            )

    @patch("cdse_download.utils.search.get_collection_handler")
    def test_search_with_filters(self, mock_get_handler: Mock) -> None:
        """Test search with additional filters."""
        mock_handler = Mock()
        mock_handler.search_products_sync.return_value = [self.create_test_product()]
        mock_get_handler.return_value = mock_handler

        products = search_by_area_and_time(
            collection_id="SENTINEL-2",
            product_types=["L2A"],
            processing_levels=["L2A"],
            cloud_cover=(0, 20),
            limit=10,
        )

        assert len(products) == 1
        call_args = mock_handler.search_products_sync.call_args
        assert call_args[1]["product_types"] == ["L2A"]
        assert call_args[1]["processing_levels"] == ["L2A"]
        assert call_args[1]["cloud_cover"] == (0, 20)
        assert call_args[1]["limit"] == 10


class TestSearchAndSaveToGeopackage:
    """Tests for search_and_save_to_geopackage function."""

    def create_test_product(self) -> CDSEProduct:
        """Create a test product."""
        return CDSEProduct(
            id="test_product",
            collection="SENTINEL-2",
            title="Test Product",
            description="Test description",
            geometry={
                "type": "Polygon",
                "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
            },
            properties={},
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

    @patch("cdse_download.utils.search.save_search_results_to_geopackage")
    @patch("cdse_download.utils.search.search_by_area_and_time")
    def test_search_and_save_success(self, mock_search: Mock, mock_save: Mock) -> None:
        """Test successful search and save."""
        products = [self.create_test_product()]
        mock_search.return_value = products
        mock_save.return_value = Path("output.gpkg")

        result_products, result_path = search_and_save_to_geopackage(
            collection_id="SENTINEL-2",
            output_path="output.gpkg",
            start_date=datetime(2023, 6, 1),
            end_date=datetime(2023, 6, 30),
        )

        assert result_products == products
        assert result_path == Path("output.gpkg")
        mock_search.assert_called_once()
        mock_save.assert_called_once_with(
            products=products,
            output_path="output.gpkg",
            layer_name="search_results",
        )


class TestSearchMultipleCollections:
    """Tests for search_multiple_collections function."""

    def create_test_product(self, collection: str) -> CDSEProduct:
        """Create a test product for a collection."""
        return CDSEProduct(
            id=f"test_product_{collection}",
            collection=collection,
            title="Test Product",
            description="Test description",
            geometry={},
            properties={},
            assets={},
            download_url="https://example.com/product.zip",
            file_size=1024000,
            checksum="abc123",
            processing_level="L2A",
            platform=f"{collection}-A",
            instrument="MSI",
            product_type="L2A",
            sensing_time=datetime(2023, 6, 15, 12, 0, 0),
        )

    @patch("cdse_download.utils.search.search_by_area_and_time")
    def test_search_multiple_collections_success(self, mock_search: Mock) -> None:
        """Test successful search across multiple collections."""

        def search_side_effect(collection_id: str, **kwargs) -> list[CDSEProduct]:
            return [self.create_test_product(collection_id)]

        mock_search.side_effect = search_side_effect

        results = search_multiple_collections(
            collection_ids=["SENTINEL-2", "LANDSAT-8"],
            start_date=datetime(2023, 6, 1),
            end_date=datetime(2023, 6, 30),
        )

        assert len(results) == 2
        assert "SENTINEL-2" in results
        assert "LANDSAT-8" in results
        assert len(results["SENTINEL-2"]) == 1
        assert len(results["LANDSAT-8"]) == 1
        assert mock_search.call_count == 2

    @patch("cdse_download.utils.search.search_by_area_and_time")
    def test_search_multiple_collections_with_errors(self, mock_search: Mock) -> None:
        """Test search with some collections failing."""

        def search_side_effect(collection_id: str, **kwargs) -> list[CDSEProduct]:
            if collection_id == "SENTINEL-2":
                return [self.create_test_product(collection_id)]
            raise Exception("Search failed")

        mock_search.side_effect = search_side_effect

        results = search_multiple_collections(
            collection_ids=["SENTINEL-2", "LANDSAT-8"],
            start_date=datetime(2023, 6, 1),
            end_date=datetime(2023, 6, 30),
        )

        assert len(results) == 2
        assert len(results["SENTINEL-2"]) == 1
        assert len(results["LANDSAT-8"]) == 0  # Failed search returns empty list


class TestSaveMultipleCollectionsToGeopackage:
    """Tests for save_multiple_collections_to_geopackage function."""

    def create_test_product(self, collection: str, product_id: str) -> CDSEProduct:
        """Create a test product."""
        return CDSEProduct(
            id=product_id,
            collection=collection,
            title="Test Product",
            description="Test description",
            geometry={
                "type": "Polygon",
                "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
            },
            properties={},
            assets={},
            download_url="https://example.com/product.zip",
            file_size=1024000,
            checksum="abc123",
            processing_level="L2A",
            platform=f"{collection}-A",
            instrument="MSI",
            product_type="L2A",
            sensing_time=datetime(2023, 6, 15, 12, 0, 0),
        )

    @patch("cdse_download.utils.search.save_search_results_to_geopackage")
    def test_save_separate_layers(self, mock_save: Mock) -> None:
        """Test saving to separate layers."""
        mock_save.return_value = Path("output.gpkg")

        collection_results = {
            "SENTINEL-2": [self.create_test_product("SENTINEL-2", "s2_1")],
            "LANDSAT-8": [self.create_test_product("LANDSAT-8", "l8_1")],
        }

        result_path = save_multiple_collections_to_geopackage(
            collection_results=collection_results,
            output_path="output.gpkg",
            separate_layers=True,
        )

        assert result_path == Path("output.gpkg")
        assert mock_save.call_count == 2

        # Check the layer names
        calls = mock_save.call_args_list
        layer_names = [call[1]["layer_name"] for call in calls]
        assert "sentinel_2_results" in layer_names
        assert "landsat_8_results" in layer_names

    @patch("cdse_download.utils.search.save_search_results_to_geopackage")
    def test_save_combined_layer(self, mock_save: Mock) -> None:
        """Test saving to combined layer."""
        mock_save.return_value = Path("output.gpkg")

        collection_results = {
            "SENTINEL-2": [self.create_test_product("SENTINEL-2", "s2_1")],
            "LANDSAT-8": [self.create_test_product("LANDSAT-8", "l8_1")],
        }

        result_path = save_multiple_collections_to_geopackage(
            collection_results=collection_results,
            output_path="output.gpkg",
            separate_layers=False,
        )

        assert result_path == Path("output.gpkg")
        assert mock_save.call_count == 1

        # Check combined products
        call_args = mock_save.call_args
        products = call_args[1]["products"]
        assert len(products) == 2
        assert call_args[1]["layer_name"] == "all_collections_results"

    def test_save_no_products(self) -> None:
        """Test error when no products to save."""
        collection_results = {
            "SENTINEL-2": [],
            "LANDSAT-8": [],
        }

        with pytest.raises(ValueError, match="No products to save"):
            save_multiple_collections_to_geopackage(
                collection_results=collection_results,
                output_path="output.gpkg",
                separate_layers=False,
            )

    @patch("cdse_download.utils.search.save_search_results_to_geopackage")
    def test_save_skip_empty_collections(self, mock_save: Mock) -> None:
        """Test skipping empty collections in separate layers mode."""
        mock_save.return_value = Path("output.gpkg")

        collection_results = {
            "SENTINEL-2": [self.create_test_product("SENTINEL-2", "s2_1")],
            "LANDSAT-8": [],  # Empty
        }

        result_path = save_multiple_collections_to_geopackage(
            collection_results=collection_results,
            output_path="output.gpkg",
            separate_layers=True,
        )

        assert result_path == Path("output.gpkg")
        assert mock_save.call_count == 1  # Only called for SENTINEL-2
