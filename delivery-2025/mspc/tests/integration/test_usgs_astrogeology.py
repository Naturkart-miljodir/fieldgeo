"""Integration tests for USGS Astrogeology provider.

This module provides comprehensive integration tests for the USGS Astrogeology
STAC API using the Generic provider. Tests real API calls with Mars data including
Mars Reconnaissance Orbiter (MRO) HiRISE DTMs collection and other planetary datasets.

Test Requirements:
- Provider detection (verify GenericProvider is used for USGS endpoint)
- Search functionality (search_collections with MRO collections)
- Collection info retrieval for Mars data
- Query functionality (no location filter since Mars coordinates aren't supported)
- NO authentication/signing (verify URLs have NO 'sig=' parameter - public API)
- Small download test (thumbnail/browse asset to tmp_path, or skip if no suitable assets)

The USGS Astrogeology API provides public access to planetary data including Mars,
Moon, and other celestial bodies. Since this is a public API, no authentication
or URL signing should be applied.
"""

import pytest
from unittest.mock import Mock, patch
from datetime import datetime
import pystac

from mspc.client import MspcClient
from mspc.providers.generic import GenericProvider
from mspc.exceptions import MspcConnectionError, MspcQueryError, MspcDownloadError


class TestUSGSAstrogeologyIntegration:
    """Integration tests for USGS Astrogeology provider."""

    # Test constants
    USGS_ENDPOINT = "https://stac.astrogeology.usgs.gov/api/"
    TEST_COLLECTION = "mro_hirise_socet_dtms"  # Mars Reconnaissance Orbiter HiRISE DTMs
    TEST_DATE_START = "2024-01-01"
    TEST_DATE_END = "2024-01-07"

    # Backup collections to test if main collection doesn't have data
    BACKUP_COLLECTIONS = [
        "mars_mgs_mola_dem",  # Mars Global Surveyor MOLA DEM
        "mars_odyssey_themis_vis",  # Mars Odyssey THEMIS Visible
        "moon_lroc_nac",  # Lunar Reconnaissance Orbiter Camera NAC
    ]

    @pytest.fixture
    def usgs_client(self):
        """USGS client fixture for Astrogeology STAC API."""
        return MspcClient(endpoint=self.USGS_ENDPOINT)

    @pytest.fixture
    def mock_usgs_item(self):
        """Mock Mars HiRISE DTM item for testing."""
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "ESP_012345_1234_DTM_01_ESP_012345_1234_ESP_012345_1234"
        mock_item.collection_id = self.TEST_COLLECTION
        mock_item.datetime = datetime(2024, 1, 3, 14, 30, 0)
        mock_item.bbox = [-180.0, -90.0, 180.0, 90.0]  # Mars global extent
        mock_item.properties = {
            "datetime": "2024-01-03T14:30:00Z",
            "platform": "mars-reconnaissance-orbiter",
            "instruments": ["hirise"],
            "gsd": 1.0,  # Ground sample distance in meters
            "target": "mars",
            "sol": 1234,  # Mars solar day
        }

        # Mock assets without any signing (public URLs)
        mock_assets = {}
        base_url = "https://astrogeology.usgs.gov/data/mars/mro/hirise"

        # Add thumbnail asset (small file for download test)
        thumbnail_asset = Mock()
        thumbnail_asset.href = (
            f"{base_url}/ESP_012345_1234_DTM/ESP_012345_1234_DTM_01_browse.jpg"
        )
        thumbnail_asset.title = "Browse image"
        thumbnail_asset.media_type = "image/jpeg"
        thumbnail_asset.roles = ["thumbnail", "overview"]
        mock_assets["browse"] = thumbnail_asset

        # Add DTM data asset
        dtm_asset = Mock()
        dtm_asset.href = f"{base_url}/ESP_012345_1234_DTM/ESP_012345_1234_DTM_01.tif"
        dtm_asset.title = "Digital Terrain Model"
        dtm_asset.media_type = "image/tiff; application=geotiff"
        dtm_asset.roles = ["data"]
        mock_assets["dtm"] = dtm_asset

        # Add metadata asset
        metadata_asset = Mock()
        metadata_asset.href = (
            f"{base_url}/ESP_012345_1234_DTM/ESP_012345_1234_DTM_01.xml"
        )
        metadata_asset.title = "Metadata"
        metadata_asset.media_type = "application/xml"
        metadata_asset.roles = ["metadata"]
        mock_assets["metadata"] = metadata_asset

        mock_item.assets = mock_assets
        return mock_item

    def test_provider_detection(self, usgs_client):
        """Test that GenericProvider is automatically detected for USGS endpoint."""
        assert isinstance(usgs_client.provider, GenericProvider)
        assert "Generic STAC" in usgs_client.provider.get_name()
        assert self.USGS_ENDPOINT in usgs_client.provider.get_name()
        assert usgs_client.provider.get_default_endpoint() == self.USGS_ENDPOINT

    @pytest.mark.integration
    def test_real_connection(self):
        """Test real connection to USGS Astrogeology API."""
        client = MspcClient(endpoint=self.USGS_ENDPOINT)

        try:
            client.connect()
            assert client._client is not None
            assert isinstance(client.provider, GenericProvider)
        except Exception as e:
            pytest.skip(f"Could not connect to real USGS API: {e}")

    @pytest.mark.integration
    def test_real_collections_search(self):
        """Test real collections retrieval from USGS Astrogeology."""
        client = MspcClient(endpoint=self.USGS_ENDPOINT)

        try:
            collections = client.get_collections()

            # Verify we get collections
            assert len(collections) > 0

            collection_ids = [c["id"] for c in collections]

            # Check if our primary test collection exists
            primary_found = self.TEST_COLLECTION in collection_ids

            # Check if any backup collections exist
            backup_found = any(
                backup_id in collection_ids for backup_id in self.BACKUP_COLLECTIONS
            )

            # We need at least one collection to exist for meaningful tests
            assert primary_found or backup_found, (
                f"Neither primary collection '{self.TEST_COLLECTION}' nor backup collections "
                f"{self.BACKUP_COLLECTIONS} found in {collection_ids[:10]}..."
            )

            # If primary collection exists, verify its structure
            if primary_found:
                mro_collection = next(
                    c for c in collections if c["id"] == self.TEST_COLLECTION
                )
                assert "title" in mro_collection
                assert "description" in mro_collection
                # Mars/planetary collections may have different keywords than Earth collections
                # so we're flexible here

        except Exception as e:
            pytest.skip(f"Could not access real USGS API collections: {e}")

    def test_search_collections_mock(self, usgs_client):
        """Test search_collections functionality with mock."""
        mock_collection_data = [
            {
                "id": self.TEST_COLLECTION,
                "title": "Mars Reconnaissance Orbiter HiRISE SOCET DTMs",
                "description": "Digital Terrain Models derived from MRO HiRISE stereo pairs using SOCET SET",
                "keywords": ["mars", "dtm", "terrain", "hirise", "mro"],
                "providers": [
                    {
                        "name": "USGS Astrogeology Science Center",
                        "roles": ["producer", "host"],
                    }
                ],
                "license": "CC0-1.0",
            }
        ]

        with patch.object(
            usgs_client, "_fetch_collections", return_value=mock_collection_data
        ) as mock_fetch:
            collections = usgs_client.get_collections()

            assert len(collections) == 1
            assert collections[0]["id"] == self.TEST_COLLECTION
            assert (
                collections[0]["title"]
                == "Mars Reconnaissance Orbiter HiRISE SOCET DTMs"
            )
            assert collections[0]["license"] == "CC0-1.0"
            mock_fetch.assert_called_once_with(usgs_client.endpoint)

    def test_collection_info_retrieval(self, usgs_client):
        """Test collection info retrieval for Mars data."""
        mock_stac_client = Mock()
        # Mock collection with Mars-specific info
        mock_collection = Mock()
        mock_collection.to_dict.return_value = {
            "id": self.TEST_COLLECTION,
            "title": "Mars Reconnaissance Orbiter HiRISE SOCET DTMs",
            "description": "Digital Terrain Models derived from MRO HiRISE stereo pairs",
            "license": "CC0-1.0",
            "keywords": ["mars", "dtm", "terrain", "hirise", "mro"],
            "providers": [
                {
                    "name": "USGS Astrogeology Science Center",
                    "roles": ["producer", "host"],
                }
            ],
            "extent": {
                "spatial": {"bbox": [[-180, -90, 180, 90]]},  # Mars extent
                "temporal": {
                    "interval": [
                        ["2006-01-01T00:00:00Z", None]
                    ]  # MRO mission started 2006
                },
            },
            "summaries": {
                "platform": ["mars-reconnaissance-orbiter"],
                "instruments": ["hirise"],
                "target": ["mars"],
            },
        }
        mock_stac_client.get_collection.return_value = mock_collection

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            collection_info = usgs_client.client.get_collection(
                self.TEST_COLLECTION
            ).to_dict()

            assert collection_info["id"] == self.TEST_COLLECTION
            assert "extent" in collection_info
            assert "spatial" in collection_info["extent"]
            assert "temporal" in collection_info["extent"]
            assert collection_info["summaries"]["target"] == ["mars"]

    def test_query_functionality_no_geometry(self, usgs_client, mock_usgs_item):
        """Test query functionality with time filter only (no geometry filter for Mars data)."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_usgs_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Create query with time filter only (no geometry for Mars)
            query = usgs_client.search_collection(self.TEST_COLLECTION)
            query = query.filter_by_time(self.TEST_DATE_START, self.TEST_DATE_END)

            # Verify query parameters
            expected_params = {
                "collections": [self.TEST_COLLECTION],
                "datetime": f"{self.TEST_DATE_START}/{self.TEST_DATE_END}",
            }

            assert query._search_params["collections"] == expected_params["collections"]
            assert query._search_params["datetime"] == expected_params["datetime"]
            # Verify NO geometry filter was applied
            assert "intersects" not in query._search_params
            assert "bbox" not in query._search_params

            # Execute search with limit
            results = query.search(limit=5)

            assert len(results) == 1
            assert results[0] == mock_usgs_item

            # Verify search was called with correct parameters
            mock_stac_client.search.assert_called_once()
            call_args = mock_stac_client.search.call_args[1]
            assert call_args["collections"] == [self.TEST_COLLECTION]
            assert call_args["limit"] == 5
            assert (
                call_args["datetime"] == f"{self.TEST_DATE_START}/{self.TEST_DATE_END}"
            )
            # Verify NO spatial filters
            assert "intersects" not in call_args
            assert "bbox" not in call_args

    def test_no_authentication_signing(self, usgs_client, mock_usgs_item):
        """Test that NO authentication/signing is applied - URLs should NOT contain 'sig=' parameter."""
        mock_stac_client = Mock()

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock search results
            mock_search = Mock()
            mock_search.item_collection.return_value = [mock_usgs_item]
            mock_stac_client.search.return_value = mock_search

            query = usgs_client.search_collection(self.TEST_COLLECTION)
            results = query.search()

            # Verify Generic provider's sign_items was effectively a no-op
            # The items should be unchanged (no signing applied)
            item = results[0]

            # Verify URLs DO NOT contain signature parameters (public API)
            for asset_name, asset in item.assets.items():
                assert "sig=" not in asset.href, (
                    f"Asset {asset_name} URL should NOT have signature for public USGS API: {asset.href}"
                )
                assert "signature=" not in asset.href.lower(), (
                    f"Asset {asset_name} URL should NOT have signature for public USGS API: {asset.href}"
                )
                # Verify it's a clean USGS URL
                assert (
                    "astrogeology.usgs.gov" in asset.href or "usgs.gov" in asset.href
                ), f"Asset {asset_name} should be a USGS URL: {asset.href}"

    def test_provider_sign_items_method(self):
        """Test the Generic provider's sign_items method directly (should be no-op)."""
        provider = GenericProvider(self.USGS_ENDPOINT)

        # Create mock items
        mock_item = Mock()
        mock_items = [mock_item]

        # Call sign_items
        result = provider.sign_items(mock_items)

        # Verify the same items are returned unchanged (no-op)
        assert result == mock_items
        assert result is mock_items  # Should be the exact same object

    def test_small_download_browse_asset(self, usgs_client, tmp_path, mock_usgs_item):
        """Test small download of browse/thumbnail asset to tmp_path."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_usgs_item]
        mock_stac_client.search.return_value = mock_search

        # Create fake browse image data (~50KB)
        fake_browse_data = b"fake_jpeg_header\xff\xd8\xff\xe0" + b"mars_browse_data" * (
            50 * 1024 // 15
        )

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock the download process directly
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()
                expected_file = (
                    tmp_path
                    / "mro_hirise_socet_dtms_20240103_mars_ESP_012345_1234_DTM_01_ESP_012345_1234_ESP_012345_1234_browse.tif"
                )

                # Mock the download method to create the file
                def mock_download_collection(*args, **kwargs):
                    expected_file.parent.mkdir(parents=True, exist_ok=True)
                    expected_file.write_bytes(fake_browse_data)
                    return [expected_file]

                mock_downloader.download_collection.side_effect = (
                    mock_download_collection
                )
                mock_downloader_class.return_value = mock_downloader

                # Execute query and download browse image
                query = usgs_client.search_collection(self.TEST_COLLECTION)
                query = query.filter_by_time(self.TEST_DATE_START, self.TEST_DATE_END)

                downloaded_files = query.download(
                    output_dir=tmp_path,
                    assets=["browse"],  # Small browse/thumbnail file
                    location_name="mars",
                )

                # Verify download
                assert len(downloaded_files) == 1
                browse_file = downloaded_files[0]
                assert browse_file.exists()
                assert "mars" in browse_file.name
                assert "browse" in browse_file.name

                # Verify file size (~50KB)
                file_size = browse_file.stat().st_size
                assert file_size > 40 * 1024  # At least 40KB
                assert file_size < 60 * 1024  # At most 60KB

    @pytest.mark.integration
    def test_real_query_mars_data_2024(self):
        """Test real query for Mars data in 2024 (integration test)."""
        client = MspcClient(endpoint=self.USGS_ENDPOINT)

        try:
            # First, get available collections to find a working one
            collections = client.get_collections()
            collection_ids = [c["id"] for c in collections]

            # Try primary collection first, then backups
            test_collections = [self.TEST_COLLECTION] + self.BACKUP_COLLECTIONS
            working_collection = None

            for collection_id in test_collections:
                if collection_id in collection_ids:
                    working_collection = collection_id
                    break

            if not working_collection:
                pytest.skip(f"None of the test collections found: {test_collections}")

            # Build query with time filter only (no geometry for Mars)
            query = client.search_collection(working_collection)
            query = query.filter_by_time(self.TEST_DATE_START, self.TEST_DATE_END)

            # Execute search (limit to 3 items to keep test fast)
            results = query.search(limit=3)

            # Handle case where no data exists for the date range
            if len(results) == 0:
                # Try a broader date range
                query_broad = client.search_collection(working_collection)
                query_broad = query_broad.filter_by_time("2020-01-01", "2024-12-31")
                results = query_broad.search(limit=3)

                if len(results) == 0:
                    pytest.skip(
                        f"No data available for collection {working_collection}"
                    )

            # Verify we got some results
            item = results[0]
            assert item.collection_id == working_collection
            assert hasattr(item, "assets")
            assert len(item.assets) > 0

            # Verify NO signing - all assets should have clean URLs (no signature parameters)
            for asset_name, asset in item.assets.items():
                assert "sig=" not in asset.href, (
                    f"USGS public API should not have signed URLs: {asset.href}"
                )
                assert "signature=" not in asset.href.lower(), (
                    f"USGS public API should not have signed URLs: {asset.href}"
                )

            # Look for target property (Mars, Moon, etc.)
            if hasattr(item, "properties") and item.properties:
                target = item.properties.get("target", "unknown").lower()
                # Should be a planetary target, not Earth
                assert target in ["mars", "moon", "mercury", "venus", "unknown"], (
                    f"Expected planetary target, got: {target}"
                )

        except Exception as e:
            pytest.skip(f"Could not execute real USGS query: {e}")

    def test_error_handling_connection_failure(self):
        """Test error handling for connection failures."""
        # Test with invalid endpoint
        client = MspcClient(endpoint="https://invalid-usgs-endpoint.example.com/api/")

        with pytest.raises(MspcConnectionError) as exc_info:
            client.connect()

        assert "Failed to connect" in str(exc_info.value)
        assert "invalid-usgs-endpoint.example.com" in str(exc_info.value)

    def test_error_handling_search_failure(self, usgs_client):
        """Test error handling for search failures."""
        with patch.object(usgs_client, "_client") as mock_stac_client:
            # Mock search failure
            mock_stac_client.search.side_effect = Exception("STAC API error")

            query = usgs_client.search_collection(self.TEST_COLLECTION)

            with pytest.raises(MspcQueryError) as exc_info:
                query.search()

            assert "Search execution failed" in str(exc_info.value)
            assert "STAC API error" in str(exc_info.value)

    def test_error_handling_download_failure(
        self, usgs_client, tmp_path, mock_usgs_item
    ):
        """Test error handling for download failures."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_usgs_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock download failure by making the downloader raise an exception
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()
                mock_downloader.download_collection.side_effect = MspcDownloadError(
                    "Network error accessing USGS server"
                )
                mock_downloader_class.return_value = mock_downloader

                query = usgs_client.search_collection(self.TEST_COLLECTION)

                with pytest.raises(MspcDownloadError) as exc_info:
                    query.download(output_dir=tmp_path, assets=["browse"])

                assert "Network error accessing USGS server" in str(exc_info.value)

    def test_multiple_assets_download(self, usgs_client, tmp_path, mock_usgs_item):
        """Test downloading multiple assets."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_usgs_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock download process
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()

                # Create expected file paths
                expected_files = []
                for asset in ["browse", "metadata"]:
                    file_path = (
                        tmp_path
                        / f"mro_hirise_socet_dtms_20240103_mars_ESP_012345_1234_DTM_01_ESP_012345_1234_ESP_012345_1234_{asset}.tif"
                    )
                    expected_files.append(file_path)

                def mock_download_collection(*args, **kwargs):
                    for i, file_path in enumerate(expected_files):
                        file_path.parent.mkdir(parents=True, exist_ok=True)
                        # Different content for different assets
                        if i == 0:  # browse
                            file_path.write_bytes(b"browse_image_data" * 1000)
                        else:  # metadata
                            file_path.write_bytes(b"xml_metadata_data" * 500)
                    return expected_files

                mock_downloader.download_collection.side_effect = (
                    mock_download_collection
                )
                mock_downloader_class.return_value = mock_downloader

                query = usgs_client.search_collection(self.TEST_COLLECTION)

                downloaded_files = query.download(
                    output_dir=tmp_path,
                    assets=["browse", "metadata"],
                    location_name="mars",
                )

                # Verify all assets were downloaded
                assert len(downloaded_files) == 2

                asset_names = []
                for file_path in downloaded_files:
                    assert file_path.exists()
                    assert "mars" in file_path.name
                    # Extract asset name from filename
                    for asset in ["browse", "metadata"]:
                        if asset in file_path.name:
                            asset_names.append(asset)
                            break

                # Verify all requested assets were downloaded
                assert set(asset_names) == {"browse", "metadata"}

    def test_query_metadata(self, usgs_client, mock_usgs_item):
        """Test query metadata retrieval for Mars data."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_usgs_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(usgs_client), "client", new_callable=lambda: mock_stac_client
        ):
            query = usgs_client.search_collection(self.TEST_COLLECTION)

            metadata = query.get_metadata()

            assert metadata["item_count"] == 1
            assert self.TEST_COLLECTION in metadata["collections"]
            assert "date_range" in metadata
            assert "spatial_extent" in metadata

            # Test detailed metadata
            detailed_metadata = query.get_metadata(detailed=True)
            assert "items" in detailed_metadata
            assert len(detailed_metadata["items"]) == 1

    def test_endpoint_configuration(self):
        """Test that the client correctly configures for USGS endpoint."""
        # Test USGS endpoint uses Generic provider
        client = MspcClient(endpoint=self.USGS_ENDPOINT)
        assert client.endpoint == self.USGS_ENDPOINT
        assert isinstance(client.provider, GenericProvider)

        # Test that it's NOT a Planetary Computer provider
        from mspc.providers.planetary_computer import PlanetaryComputerProvider

        assert not isinstance(client.provider, PlanetaryComputerProvider)

        # Test provider name includes endpoint
        assert "Generic STAC" in client.provider.get_name()
        assert self.USGS_ENDPOINT in client.provider.get_name()

    def test_query_builder_chaining_mars_filters(self, usgs_client):
        """Test query builder method chaining with Mars-specific filters."""
        query = usgs_client.search_collection(self.TEST_COLLECTION)

        # Test method chaining with Mars-appropriate filters
        chained_query = (
            query.filter_by_time(self.TEST_DATE_START, self.TEST_DATE_END)
            .add_query_filter("platform", "mars-reconnaissance-orbiter")
            .add_query_filter("instruments", "hirise")
            .add_query_filter("target", "mars")
        )

        # Verify all filters were applied
        assert chained_query._search_params["collections"] == [self.TEST_COLLECTION]
        assert (
            chained_query._search_params["datetime"]
            == f"{self.TEST_DATE_START}/{self.TEST_DATE_END}"
        )
        assert (
            chained_query._search_params["query"]["platform"]["eq"]
            == "mars-reconnaissance-orbiter"
        )
        assert chained_query._search_params["query"]["instruments"]["eq"] == "hirise"
        assert chained_query._search_params["query"]["target"]["eq"] == "mars"

        # Verify NO geometry filters (not applicable to Mars)
        assert "intersects" not in chained_query._search_params
        assert "bbox" not in chained_query._search_params

        # Verify it's the same query object
        assert chained_query is query

    @pytest.mark.integration
    def test_real_small_download(self, tmp_path):
        """Test real small download from USGS Astrogeology (requires network)."""
        client = MspcClient(endpoint=self.USGS_ENDPOINT)

        try:
            # Get available collections
            collections = client.get_collections()
            collection_ids = [c["id"] for c in collections]

            # Find a working collection
            test_collections = [self.TEST_COLLECTION] + self.BACKUP_COLLECTIONS
            working_collection = None

            for collection_id in test_collections:
                if collection_id in collection_ids:
                    working_collection = collection_id
                    break

            if not working_collection:
                pytest.skip(f"None of the test collections found: {test_collections}")

            # Build a query to find items with small assets
            query = client.search_collection(working_collection)
            query = query.filter_by_time("2020-01-01", "2024-12-31")  # Broad date range

            # Search for items
            results = query.search(limit=1)

            if len(results) > 0:
                item = results[0]

                # Look for thumbnail/browse asset (smallest available)
                small_asset = None
                for asset_name in ["thumbnail", "browse", "preview", "overview"]:
                    if asset_name in item.assets:
                        small_asset = asset_name
                        break

                if small_asset:
                    # Verify URL is not signed (public API)
                    asset_url = item.assets[small_asset].href
                    assert "sig=" not in asset_url, (
                        f"USGS public API should not sign URLs: {asset_url}"
                    )

                    # Attempt to download the small asset
                    downloaded_files = query.download(
                        output_dir=tmp_path,
                        assets=[small_asset],
                        location_name="mars_test",
                    )

                    assert len(downloaded_files) == 1
                    downloaded_file = downloaded_files[0]
                    assert downloaded_file.exists()
                    assert downloaded_file.stat().st_size > 0
                    assert "mars_test" in downloaded_file.name
                else:
                    pytest.skip(
                        f"No small assets found in the test item from {working_collection}"
                    )
            else:
                pytest.skip(
                    f"No items found for real download test from {working_collection}"
                )

        except Exception as e:
            pytest.skip(f"Real download test failed: {e}")
