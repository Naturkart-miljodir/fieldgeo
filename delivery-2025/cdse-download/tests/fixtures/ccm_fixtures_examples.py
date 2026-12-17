"""Usage examples for CCM test fixtures.

This module demonstrates how to use the comprehensive CCM test fixtures
in different testing scenarios. All examples follow pytest conventions
and can be run with `uv run pytest`.

Run examples:
    uv run pytest tests/fixtures/ccm_fixtures_examples.py -v
"""

import pytest
from typing import Any
from unittest.mock import Mock

from cdse_download.models.types import BoundingBox, CDSEProduct

# Import all our fixtures
from .ccm_fixtures import (
    validate_oslo_pleiades_product,
    create_ccm_search_query,
    OSLO_PLEIADES_PRODUCT_NAME,
    OSLO_PLEIADES_COLLECTION,
    OSLO_PLEIADES_FILE_SIZE,
    OSLO_PLEIADES_MD5,
)


class TestCCMFixturesBasicUsage:
    """Examples of basic fixture usage."""

    def test_oslo_bbox_fixture(self, oslo_pleiades_bbox: BoundingBox):
        """Test the Oslo bounding box fixture."""
        # Verify the bbox covers Oslo area
        assert oslo_pleiades_bbox.west < oslo_pleiades_bbox.east
        assert oslo_pleiades_bbox.south < oslo_pleiades_bbox.north
        assert oslo_pleiades_bbox.crs == "EPSG:4326"
        
        # Check it's approximately Oslo coordinates
        assert 10.0 < oslo_pleiades_bbox.west < 11.0
        assert 59.0 < oslo_pleiades_bbox.south < 60.0
        assert 10.0 < oslo_pleiades_bbox.east < 11.0
        assert 59.0 < oslo_pleiades_bbox.north < 61.0
        
        # Test conversion methods
        coords_list = oslo_pleiades_bbox.to_list()
        assert len(coords_list) == 4
        
        coords_dict = oslo_pleiades_bbox.to_dict()
        assert all(key in coords_dict for key in ["west", "south", "east", "north"])

    def test_oslo_footprint_fixture(self, oslo_pleiades_footprint: dict[str, Any]):
        """Test the Oslo footprint GeoJSON fixture."""
        # Verify GeoJSON structure
        assert oslo_pleiades_footprint["type"] == "Polygon"
        assert "coordinates" in oslo_pleiades_footprint
        
        # Check coordinate structure
        coordinates = oslo_pleiades_footprint["coordinates"]
        assert len(coordinates) == 1  # Single exterior ring
        assert len(coordinates[0]) == 5  # Closed polygon (5 points)
        
        # Verify first and last points are the same (closed polygon)
        assert coordinates[0][0] == coordinates[0][-1]

    def test_oslo_metadata_fixture(self, oslo_pleiades_metadata: dict[str, Any]):
        """Test the comprehensive metadata fixture."""
        # Verify essential metadata fields
        required_fields = [
            "odata_id", "product_name", "platform", "instrument", 
            "sensing_date", "file_size", "collection", "location"
        ]
        for field in required_fields:
            assert field in oslo_pleiades_metadata
        
        # Verify specific values
        assert oslo_pleiades_metadata["platform"] == "pleiades-neo"
        assert oslo_pleiades_metadata["collection"] == "ccm-optical"
        assert oslo_pleiades_metadata["location"] == "Oslo, Norway"
        assert oslo_pleiades_metadata["file_size"] == OSLO_PLEIADES_FILE_SIZE
        
        # Check quality assessment structure
        quality = oslo_pleiades_metadata["quality_assessment"]
        assert quality["overall_quality"] == "PASSED"
        assert isinstance(quality["cloud_percentage"], float)

    def test_oslo_odata_response_fixture(self, oslo_pleiades_odata_response: dict[str, Any]):
        """Test the OData API response fixture."""
        # Verify OData response structure
        assert "@odata.context" in oslo_pleiades_odata_response
        assert "@odata.count" in oslo_pleiades_odata_response
        assert "value" in oslo_pleiades_odata_response
        
        # Check product data
        products = oslo_pleiades_odata_response["value"]
        assert len(products) == 1
        
        product = products[0]
        assert product["Name"] == OSLO_PLEIADES_PRODUCT_NAME
        assert product["ContentLength"] == OSLO_PLEIADES_FILE_SIZE
        assert product["Online"] is True
        
        # Verify checksums
        checksums = product["Checksum"]
        md5_checksum = next(c for c in checksums if c["Algorithm"] == "MD5")
        assert md5_checksum["Value"] == OSLO_PLEIADES_MD5


class TestCCMFixturesAdvancedUsage:
    """Examples of advanced fixture usage and combinations."""

    def test_stac_item_fixture(self, oslo_pleiades_stac_item: dict[str, Any]):
        """Test the STAC item fixture."""
        # Verify STAC structure
        assert oslo_pleiades_stac_item["type"] == "Feature"
        assert "stac_version" in oslo_pleiades_stac_item
        assert oslo_pleiades_stac_item["id"] == OSLO_PLEIADES_PRODUCT_NAME
        
        # Check properties
        props = oslo_pleiades_stac_item["properties"]
        assert props["platform"] == "pleiades-neo"
        assert props["processing:level"] == "L3"
        assert props["gsd"] == 2.0
        
        # Verify assets
        assets = oslo_pleiades_stac_item["assets"]
        assert "data" in assets
        assert "thumbnail" in assets
        assert "metadata" in assets
        
        # Check data asset
        data_asset = assets["data"]
        assert data_asset["type"] == "image/tiff; application=geotiff; profile=cloud-optimized"
        assert "data" in data_asset["roles"]

    def test_product_fixture(self, oslo_pleiades_product: CDSEProduct):
        """Test the CDSEProduct fixture."""
        # Use the validation helper
        assert validate_oslo_pleiades_product(oslo_pleiades_product)
        
        # Test product methods
        main_asset = oslo_pleiades_product.get_main_asset()
        assert main_asset is not None
        assert "data" in main_asset.roles
        
        # Test assets by role
        data_assets = oslo_pleiades_product.get_assets_by_role("data")
        assert len(data_assets) == 1
        
        thumbnail_assets = oslo_pleiades_product.get_assets_by_role("thumbnail")
        assert len(thumbnail_assets) == 1
        
        # Test product conversion
        product_dict = oslo_pleiades_product.to_dict()
        assert product_dict["id"] == OSLO_PLEIADES_PRODUCT_NAME
        assert product_dict["collection"] == OSLO_PLEIADES_COLLECTION

    def test_download_mock_fixture(self, oslo_pleiades_download_mock: Mock):
        """Test the download mock fixture."""
        # Test mock response properties
        assert oslo_pleiades_download_mock.status_code == 200
        assert oslo_pleiades_download_mock.is_success is True
        assert oslo_pleiades_download_mock.is_error is False
        
        # Test headers
        headers = oslo_pleiades_download_mock.headers
        assert headers["content-type"] == "image/tiff; application=geotiff; profile=cloud-optimized"
        assert headers["content-length"] == str(OSLO_PLEIADES_FILE_SIZE)
        assert headers["x-checksum-md5"] == OSLO_PLEIADES_MD5
        
        # Test content
        content = oslo_pleiades_download_mock.content
        assert len(content) == OSLO_PLEIADES_FILE_SIZE
        assert content.startswith(b"MOCK_TIFF_CONTENT_")
        
        # Test streaming
        chunks = list(oslo_pleiades_download_mock.iter_bytes(chunk_size=1024))
        total_size = sum(len(chunk) for chunk in chunks)
        assert total_size == OSLO_PLEIADES_FILE_SIZE


class TestCCMFixturesCollectionInfo:
    """Examples using collection and platform information fixtures."""

    def test_collection_info_fixture(self, ccm_optical_collection_info: dict[str, Any]):
        """Test the CCM optical collection info fixture."""
        # Verify collection structure
        assert ccm_optical_collection_info["id"] == "ccm-optical"
        assert "Copernicus Contributing Missions" in ccm_optical_collection_info["title"]
        
        # Check extent
        extent = ccm_optical_collection_info["extent"]
        spatial_bbox = extent["spatial"]["bbox"][0]
        assert spatial_bbox == [-180.0, -90.0, 180.0, 90.0]  # Global extent
        
        # Check summaries
        summaries = ccm_optical_collection_info["summaries"]
        assert "pleiades-neo" in summaries["platform"]
        assert "HiRI" in summaries["instruments"]
        assert 2.0 in summaries["gsd"]
        
        # Check providers
        providers = ccm_optical_collection_info["providers"]
        airbus_provider = next(p for p in providers if "Airbus" in p["name"])
        assert "producer" in airbus_provider["roles"]

    def test_platform_info_fixture(self, pleiades_neo_platform_info: dict[str, Any]):
        """Test the Pleiades-Neo platform info fixture."""
        # Verify platform details
        assert pleiades_neo_platform_info["platform"] == "pleiades-neo"
        assert pleiades_neo_platform_info["constellation"] == "pleiades-neo"
        assert pleiades_neo_platform_info["operator"] == "Airbus Defence and Space"
        
        # Check satellites
        satellites = pleiades_neo_platform_info["satellites"]
        assert "PN03" in satellites
        assert "PN04" in satellites
        
        # Check instrument details
        hiri_instrument = pleiades_neo_platform_info["instruments"]["HiRI"]
        assert hiri_instrument["name"] == "High Resolution Imager"
        
        # Check spectral bands
        bands = hiri_instrument["spectral_bands"]
        assert "PAN" in bands
        assert bands["PAN"]["resolution"] == 0.3  # 30cm PAN
        assert bands["Blue"]["resolution"] == 1.2  # 1.2m MS


class TestCCMFixturesTestScenarios:
    """Examples using pre-configured test scenarios."""

    def test_scenarios_fixture(self, ccm_test_scenarios: dict[str, dict[str, Any]]):
        """Test the test scenarios fixture."""
        # Verify scenario structure
        assert "oslo_urban_monitoring" in ccm_test_scenarios
        assert "norway_infrastructure" in ccm_test_scenarios
        assert "arctic_monitoring" in ccm_test_scenarios
        
        # Test Oslo scenario
        oslo_scenario = ccm_test_scenarios["oslo_urban_monitoring"]
        assert oslo_scenario["name"] == "Oslo Urban Area Monitoring"
        assert oslo_scenario["expected_results"] == 1
        assert "pleiades-neo" in oslo_scenario["platforms"]
        
        # Test each scenario has required fields
        required_fields = ["name", "bbox", "temporal_extent", "platforms", "use_case"]
        for scenario_name, scenario in ccm_test_scenarios.items():
            for field in required_fields:
                assert field in scenario, f"Missing {field} in {scenario_name}"

    def test_search_query_helper(self, oslo_pleiades_bbox: BoundingBox):
        """Test the search query helper function."""
        # Create basic query
        query = create_ccm_search_query(
            bbox=oslo_pleiades_bbox,
            start_date="2024-09-01",
            end_date="2024-09-30"
        )
        
        # Verify basic structure
        assert query["collections"] == [OSLO_PLEIADES_COLLECTION]
        assert query["bbox"] == oslo_pleiades_bbox.to_list()
        assert query["datetime"] == "2024-09-01T00:00:00Z/2024-09-30T23:59:59Z"
        assert query["limit"] == 100
        
        # Create query with filters
        filtered_query = create_ccm_search_query(
            bbox=oslo_pleiades_bbox,
            start_date="2024-09-01",
            end_date="2024-09-30",
            platforms=["pleiades-neo"],
            product_types=["PNE_MS2__3"],
            max_cloud_cover=10.0
        )
        
        # Verify filters
        assert "query" in filtered_query
        query_filters = filtered_query["query"]
        assert query_filters["platform"]["in"] == ["pleiades-neo"]
        assert query_filters["product_type"]["in"] == ["PNE_MS2__3"]
        assert query_filters["eo:cloud_cover"]["lte"] == 10.0


class TestCCMFixturesIntegration:
    """Examples of using multiple fixtures together."""

    def test_complete_workflow_simulation(
        self,
        oslo_pleiades_bbox: BoundingBox,
        oslo_pleiades_odata_response: dict[str, Any],
        oslo_pleiades_product: CDSEProduct,
        oslo_pleiades_download_mock: Mock,
        ccm_test_scenarios: dict[str, dict[str, Any]]
    ):
        """Simulate a complete CCM data discovery and download workflow."""
        # 1. Use test scenario for search parameters
        scenario = ccm_test_scenarios["oslo_urban_monitoring"]
        
        # 2. Create search query
        query = create_ccm_search_query(
            bbox=oslo_pleiades_bbox,
            start_date=scenario["temporal_extent"][0],
            end_date=scenario["temporal_extent"][1],
            platforms=scenario["platforms"],
            max_cloud_cover=scenario["max_cloud_cover"]
        )
        
        # Verify query matches scenario expectations
        assert query["bbox"] == scenario["bbox"]
        
        # 3. Simulate API response (would normally come from actual API call)
        api_response = oslo_pleiades_odata_response
        products = api_response["value"]
        assert len(products) == scenario["expected_results"]
        
        # 4. Convert to product object
        product = oslo_pleiades_product
        assert validate_oslo_pleiades_product(product)
        
        # 5. Simulate download
        download_response = oslo_pleiades_download_mock
        assert download_response.status_code == 200
        assert len(download_response.content) == product.file_size
        
        # 6. Verify workflow integrity
        assert product.checksum == download_response.headers["x-checksum-md5"]
        assert product.download_url == download_response.url

    def test_multi_fixture_consistency(
        self,
        oslo_pleiades_metadata: dict[str, Any],
        oslo_pleiades_odata_response: dict[str, Any],
        oslo_pleiades_stac_item: dict[str, Any],
        oslo_pleiades_product: CDSEProduct
    ):
        """Test consistency between different fixture representations."""
        # Extract data from different fixtures
        odata_product = oslo_pleiades_odata_response["value"][0]
        stac_props = oslo_pleiades_stac_item["properties"]
        
        # Verify consistency across fixtures
        consistency_checks = [
            # Product name/ID consistency
            oslo_pleiades_metadata["product_name"] == odata_product["Name"],
            oslo_pleiades_metadata["product_name"] == oslo_pleiades_stac_item["id"],
            oslo_pleiades_metadata["product_name"] == oslo_pleiades_product.id,
            
            # File size consistency
            oslo_pleiades_metadata["file_size"] == odata_product["ContentLength"],
            oslo_pleiades_metadata["file_size"] == oslo_pleiades_product.file_size,
            
            # Platform consistency
            oslo_pleiades_metadata["platform"] == stac_props["platform"],
            oslo_pleiades_metadata["platform"] == oslo_pleiades_product.platform,
            
            # Collection consistency
            oslo_pleiades_metadata["collection"] == oslo_pleiades_stac_item["collection"],
            oslo_pleiades_metadata["collection"] == oslo_pleiades_product.collection,
            
            # Processing level consistency
            oslo_pleiades_metadata["processing_level"] == stac_props["processing:level"],
            oslo_pleiades_metadata["processing_level"] == oslo_pleiades_product.processing_level,
        ]
        
        assert all(consistency_checks), "Fixture data is inconsistent"


# ============================================================================
# Example Test Class Using Fixtures in Real Scenarios
# ============================================================================

class TestCCMRealWorldScenarios:
    """Examples of how fixtures would be used in real CCM tests."""

    @pytest.mark.parametrize("scenario_name", [
        "oslo_urban_monitoring",
        "norway_infrastructure", 
        "arctic_monitoring"
    ])
    def test_scenario_search_validation(
        self,
        scenario_name: str,
        ccm_test_scenarios: dict[str, dict[str, Any]]
    ):
        """Test search parameter validation for different scenarios."""
        scenario = ccm_test_scenarios[scenario_name]
        
        # Create BoundingBox from scenario
        bbox = BoundingBox(
            west=scenario["bbox"][0],
            south=scenario["bbox"][1],
            east=scenario["bbox"][2],
            north=scenario["bbox"][3]
        )
        
        # Create search query
        query = create_ccm_search_query(
            bbox=bbox,
            start_date=scenario["temporal_extent"][0],
            end_date=scenario["temporal_extent"][1],
            platforms=scenario["platforms"],
            product_types=scenario.get("product_types"),
            max_cloud_cover=scenario.get("max_cloud_cover")
        )
        
        # Validate query structure
        assert query["collections"] == [OSLO_PLEIADES_COLLECTION]
        assert len(query["bbox"]) == 4
        assert "T00:00:00Z/" in query["datetime"]
        
        # Scenario-specific validations
        if scenario_name == "oslo_urban_monitoring":
            assert query["query"]["eo:cloud_cover"]["lte"] == 10.0
        elif scenario_name == "arctic_monitoring":
            # Arctic scenarios may have higher cloud tolerance
            assert query["query"]["eo:cloud_cover"]["lte"] >= 20.0

    def test_download_simulation_with_validation(
        self,
        oslo_pleiades_product: CDSEProduct,
        oslo_pleiades_download_mock: Mock
    ):
        """Test simulated download with validation checks."""
        # Pre-download validation
        assert oslo_pleiades_product.file_size > 0
        assert oslo_pleiades_product.checksum is not None
        assert oslo_pleiades_product.download_url is not None
        
        # Simulate download
        response = oslo_pleiades_download_mock
        
        # Post-download validation
        assert response.is_success
        assert response.headers["content-length"] == str(oslo_pleiades_product.file_size)
        assert response.headers["x-checksum-md5"] == oslo_pleiades_product.checksum
        
        # Content validation
        content = response.content
        assert len(content) == oslo_pleiades_product.file_size
        
        # Streaming validation
        total_streamed = 0
        for chunk in response.iter_bytes(chunk_size=8192):
            total_streamed += len(chunk)
        assert total_streamed == oslo_pleiades_product.file_size

    def test_metadata_extraction_workflow(
        self,
        oslo_pleiades_odata_response: dict[str, Any],
        pleiades_neo_platform_info: dict[str, Any]
    ):
        """Test metadata extraction and platform info correlation."""
        odata_product = oslo_pleiades_odata_response["value"][0]
        
        # Extract platform attribute from OData response
        platform_attr = next(
            attr for attr in odata_product["Attributes"] 
            if attr["Name"] == "platformName"
        )
        platform_name = platform_attr["Value"]
        
        # Correlate with platform info
        assert platform_name == pleiades_neo_platform_info["platform"]
        
        # Extract instrument info
        instrument_attr = next(
            attr for attr in odata_product["Attributes"] 
            if attr["Name"] == "instrumentName"
        )
        instrument_name = instrument_attr["Value"]
        
        # Verify instrument exists in platform info
        assert instrument_name in pleiades_neo_platform_info["instruments"]
        
        # Extract and validate processing level
        level_attr = next(
            attr for attr in odata_product["Attributes"] 
            if attr["Name"] == "processingLevel"
        )
        processing_level = level_attr["Value"]
        
        assert processing_level in pleiades_neo_platform_info["processing_levels"]


if __name__ == "__main__":
    print("CCM Fixtures Examples")
    print("====================")
    print("Run with: uv run pytest tests/fixtures/ccm_fixtures_examples.py -v")
    print()
    print("Available fixture examples:")
    print("1. Basic fixture usage (bbox, footprint, metadata)")
    print("2. Advanced fixtures (STAC items, products, download mocks)")
    print("3. Collection and platform information")
    print("4. Pre-configured test scenarios")
    print("5. Complete workflow integration")
    print("6. Real-world testing scenarios")
    print()
    print("All fixtures are type-annotated and documented for easy reuse.")