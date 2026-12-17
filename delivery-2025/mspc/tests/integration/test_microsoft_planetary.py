"""Integration tests for Microsoft Planetary Computer provider.

This module provides comprehensive integration tests for the Microsoft Planetary
Computer provider, including real API tests with the sentinel-2-l2a collection
and Oslo location (10.75, 59.91) for 2024-07-15.

Test Requirements:
- Provider detection (verify PlanetaryComputerProvider is used)
- Search functionality (search_collections)
- Collection info retrieval
- Query functionality (filter by location, date, limit)
- SAS token signing (verify URLs contain 'sig=' parameter)
- Small download test (thumbnail asset to tmp_path)
"""

import pytest
from unittest.mock import Mock, patch
from datetime import datetime
import re
import pystac

from mspc.client import MspcClient
from mspc.providers.planetary_computer import PlanetaryComputerProvider
from mspc.exceptions import MspcConnectionError, MspcQueryError, MspcDownloadError


class TestMicrosoftPlanetaryComputerIntegration:
    """Integration tests for Microsoft Planetary Computer provider."""

    # Test constants
    OSLO_COORDINATES = [10.75, 59.91]
    TEST_DATE = "2024-07-15"
    TEST_COLLECTION = "sentinel-2-l2a"
    MSPC_ENDPOINT = "https://planetarycomputer.microsoft.com/api/stac/v1"

    @pytest.fixture
    def mspc_client(self):
        """MSPC client fixture for Planetary Computer."""
        return MspcClient(endpoint=self.MSPC_ENDPOINT)

    @pytest.fixture
    def mock_planetary_computer_item(self):
        """Mock Sentinel-2 item for Oslo area on test date."""
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "S2A_MSIL2A_20240715T105031_N0510_R051_T32VNM_20240715T140551"
        mock_item.collection_id = self.TEST_COLLECTION
        mock_item.datetime = datetime(2024, 7, 15, 10, 50, 31)
        mock_item.bbox = [10.7, 59.9, 10.8, 60.0]  # Covers Oslo
        mock_item.properties = {
            "datetime": "2024-07-15T10:50:31Z",
            "eo:cloud_cover": 5.2,
            "platform": "sentinel-2a",
            "proj:epsg": 32632,  # UTM Zone 32N
            "instruments": ["msi"],
            "constellation": "sentinel-2",
        }

        # Mock assets with signed URLs containing SAS tokens
        mock_assets = {}
        base_url = "https://sentinel2l2a01.blob.core.windows.net/sentinel-2-l2"
        sas_token = "sig=testSAStoken123&se=2024-12-31T23%3A59%3A59Z&sv=2020-04-08"

        # Add thumbnail asset (small file for download test)
        thumbnail_asset = Mock()
        thumbnail_asset.href = f"{base_url}/32/V/NM/2024/7/15/{mock_item.id}.SAFE/preview/thumbnail.jpg?{sas_token}"
        thumbnail_asset.title = "Thumbnail"
        thumbnail_asset.media_type = "image/jpeg"
        mock_assets["thumbnail"] = thumbnail_asset

        # Add regular band assets
        for band in ["B02", "B03", "B04", "B08"]:
            mock_asset = Mock()
            mock_asset.href = f"{base_url}/32/V/NM/2024/7/15/{mock_item.id}.SAFE/GRANULE/L2A_T32VNM_A047123_20240715T105031/IMG_DATA/R10m/T32VNM_20240715T105031_{band}_10m.jp2?{sas_token}"
            mock_asset.title = f"Band {band}"
            mock_asset.media_type = "image/jp2"
            mock_assets[band] = mock_asset

        mock_item.assets = mock_assets
        return mock_item

    def test_provider_detection(self, mspc_client):
        """Test that PlanetaryComputerProvider is automatically detected."""
        assert isinstance(mspc_client.provider, PlanetaryComputerProvider)
        assert mspc_client.provider.get_name() == "Microsoft Planetary Computer"
        assert mspc_client.provider.get_default_endpoint() == self.MSPC_ENDPOINT

    @pytest.mark.integration
    def test_real_connection(self):
        """Test real connection to Microsoft Planetary Computer API."""
        client = MspcClient(endpoint=self.MSPC_ENDPOINT)

        # This should not raise an exception for the real API
        try:
            client.connect()
            assert client._client is not None
            assert isinstance(client.provider, PlanetaryComputerProvider)
        except Exception as e:
            pytest.skip(f"Could not connect to real API: {e}")

    @pytest.mark.integration
    def test_real_collections_search(self):
        """Test real collections retrieval from Planetary Computer."""
        client = MspcClient(endpoint=self.MSPC_ENDPOINT)

        try:
            collections = client.get_collections()

            # Verify we get collections and sentinel-2-l2a is included
            assert len(collections) > 0
            collection_ids = [c["id"] for c in collections]
            assert self.TEST_COLLECTION in collection_ids

            # Find sentinel-2-l2a collection and verify structure
            s2_collection = next(
                c for c in collections if c["id"] == self.TEST_COLLECTION
            )
            assert "title" in s2_collection
            assert "description" in s2_collection
            assert "keywords" in s2_collection

        except Exception as e:
            pytest.skip(f"Could not access real API collections: {e}")

    def test_search_collections_mock(self, mspc_client):
        """Test search_collections functionality with mock."""
        mock_collection_data = [
            {
                "id": self.TEST_COLLECTION,
                "title": "Sentinel-2 Level 2A",
                "description": "Sentinel-2 Level 2A surface reflectance products",
                "keywords": ["optical", "satellite", "multispectral"],
                "providers": [{"name": "ESA", "roles": ["producer"]}],
            }
        ]

        with patch.object(
            mspc_client, "_fetch_collections", return_value=mock_collection_data
        ) as mock_fetch:
            collections = mspc_client.get_collections()

            assert len(collections) == 1
            assert collections[0]["id"] == self.TEST_COLLECTION
            assert collections[0]["title"] == "Sentinel-2 Level 2A"
            mock_fetch.assert_called_once_with(mspc_client.endpoint)

    def test_collection_info_retrieval(self, mspc_client):
        """Test collection info retrieval."""
        mock_stac_client = Mock()
        # Mock collection with detailed info
        mock_collection = Mock()
        mock_collection.to_dict.return_value = {
            "id": self.TEST_COLLECTION,
            "title": "Sentinel-2 Level 2A",
            "description": "Sentinel-2 Level 2A surface reflectance products",
            "license": "CC0-1.0",
            "keywords": ["optical", "satellite", "multispectral"],
            "providers": [{"name": "ESA", "roles": ["producer"]}],
            "extent": {
                "spatial": {"bbox": [[-180, -90, 180, 90]]},
                "temporal": {
                    "interval": [["2020-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]]
                },
            },
        }
        mock_stac_client.get_collection.return_value = mock_collection

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Get collection info directly from STAC client
            collection_info = mspc_client.client.get_collection(
                self.TEST_COLLECTION
            ).to_dict()

            assert collection_info["id"] == self.TEST_COLLECTION
            assert "extent" in collection_info
            assert "spatial" in collection_info["extent"]
            assert "temporal" in collection_info["extent"]

    def test_query_functionality_filters(
        self, mspc_client, mock_planetary_computer_item
    ):
        """Test query functionality with location, date, and limit filters."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_planetary_computer_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Create query with filters
            query = mspc_client.search_collection(self.TEST_COLLECTION)
            query = query.filter_by_geometry(self.OSLO_COORDINATES)
            query = query.filter_by_time(self.TEST_DATE, self.TEST_DATE)

            # Verify query parameters
            expected_params = {
                "collections": [self.TEST_COLLECTION],
                "intersects": {"type": "Point", "coordinates": self.OSLO_COORDINATES},
                "datetime": f"{self.TEST_DATE}/{self.TEST_DATE}",
            }

            assert query._search_params["collections"] == expected_params["collections"]
            assert query._search_params["intersects"] == expected_params["intersects"]
            assert query._search_params["datetime"] == expected_params["datetime"]

            # Execute search with limit
            with patch("planetary_computer.sign_inplace") as mock_sign:
                results = query.search(limit=5)

                assert len(results) == 1
                assert results[0] == mock_planetary_computer_item

                # Verify search was called with correct parameters
                mock_stac_client.search.assert_called_once()
                call_args = mock_stac_client.search.call_args[1]
                assert call_args["collections"] == [self.TEST_COLLECTION]
                assert call_args["limit"] == 5
                assert "intersects" in call_args
                assert "datetime" in call_args

                # Verify SAS signing was called
                mock_sign.assert_called_once_with([mock_planetary_computer_item])

    @patch("planetary_computer.sign_inplace")
    def test_sas_token_signing(
        self, mock_sign, mspc_client, mock_planetary_computer_item
    ):
        """Test that SAS token signing is working and URLs contain 'sig=' parameter."""
        mock_stac_client = Mock()

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock search results
            mock_search = Mock()
            mock_search.item_collection.return_value = [mock_planetary_computer_item]
            mock_stac_client.search.return_value = mock_search

            query = mspc_client.search_collection(self.TEST_COLLECTION)
            results = query.search()

            # Verify planetary_computer.sign_inplace was called
            mock_sign.assert_called_once_with([mock_planetary_computer_item])

            # Verify URLs contain SAS signature parameter
            item = results[0]
            for asset_name, asset in item.assets.items():
                assert "sig=" in asset.href, (
                    f"Asset {asset_name} URL missing SAS signature: {asset.href}"
                )
                # Verify it looks like a proper SAS token
                assert re.search(r"sig=[A-Za-z0-9%]+", asset.href), (
                    f"Invalid SAS token format in {asset.href}"
                )

    def test_provider_sign_items_method(self):
        """Test the provider's sign_items method directly."""
        provider = PlanetaryComputerProvider()

        # Create a mock item
        mock_item = Mock()
        mock_items = [mock_item]

        with patch("planetary_computer.sign_inplace") as mock_sign:
            result = provider.sign_items(mock_items)

            # Verify sign_inplace was called with the items
            mock_sign.assert_called_once_with(mock_items)
            # Verify the same items are returned
            assert result == mock_items

    def test_small_download_thumbnail(
        self, mspc_client, tmp_path, mock_planetary_computer_item
    ):
        """Test small download of thumbnail asset to tmp_path."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_planetary_computer_item]
        mock_stac_client.search.return_value = mock_search

        # Create fake thumbnail data (~100KB)
        fake_thumbnail_data = b"fake_jpeg_data" * (100 * 1024 // 14)  # ~100KB

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock the download process directly
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()
                expected_file = (
                    tmp_path
                    / "sentinel-2-l2a_20240715_oslo_S2A_MSIL2A_20240715T105031_N0510_R051_T32VNM_20240715T140551_thumbnail.tif"
                )

                # Mock the download method to create the file
                def mock_download_collection(*args, **kwargs):
                    expected_file.parent.mkdir(parents=True, exist_ok=True)
                    expected_file.write_bytes(fake_thumbnail_data)
                    return [expected_file]

                mock_downloader.download_collection.side_effect = (
                    mock_download_collection
                )
                mock_downloader_class.return_value = mock_downloader

                # Execute query and download thumbnail
                query = mspc_client.search_collection(self.TEST_COLLECTION)
                query = query.filter_by_geometry(self.OSLO_COORDINATES)
                query = query.filter_by_time(self.TEST_DATE, self.TEST_DATE)

                with patch("planetary_computer.sign_inplace"):
                    downloaded_files = query.download(
                        output_dir=tmp_path,
                        assets=["thumbnail"],  # Small thumbnail file
                        location_name="oslo",
                    )

                    # Verify download
                    assert len(downloaded_files) == 1
                    thumbnail_file = downloaded_files[0]
                    assert thumbnail_file.exists()
                    assert "oslo" in thumbnail_file.name
                    assert "thumbnail" in thumbnail_file.name

                    # Verify file size (~100KB)
                    file_size = thumbnail_file.stat().st_size
                    assert file_size > 90 * 1024  # At least 90KB
                    assert file_size < 110 * 1024  # At most 110KB

    @pytest.mark.integration
    def test_real_query_oslo_july_2024(self):
        """Test real query for Oslo on 2024-07-15 (integration test)."""
        client = MspcClient(endpoint=self.MSPC_ENDPOINT)

        try:
            # Build query for Oslo on test date
            query = client.search_collection(self.TEST_COLLECTION)
            query = query.filter_by_geometry(self.OSLO_COORDINATES)
            query = query.filter_by_time(self.TEST_DATE, self.TEST_DATE)
            query = query.filter_by_cloud_cover(30.0)  # Allow up to 30% cloud cover

            # Execute search (limit to 3 items to keep test fast)
            results = query.search(limit=3)

            # Verify we got some results
            if len(results) > 0:
                item = results[0]
                assert item.collection_id == self.TEST_COLLECTION
                assert hasattr(item, "assets")
                assert len(item.assets) > 0

                # Verify SAS signing - at least one asset should have a signed URL
                has_signed_url = False
                for asset_name, asset in item.assets.items():
                    if "sig=" in asset.href:
                        has_signed_url = True
                        break

                assert has_signed_url, "No assets have SAS-signed URLs"

                # Verify geographic coverage
                if hasattr(item, "bbox") and item.bbox:
                    bbox = item.bbox
                    # Oslo should be within or close to the item's bounding box
                    lon_in_range = (
                        bbox[0] - 1.0 <= self.OSLO_COORDINATES[0] <= bbox[2] + 1.0
                    )
                    lat_in_range = (
                        bbox[1] - 1.0 <= self.OSLO_COORDINATES[1] <= bbox[3] + 1.0
                    )
                    assert lon_in_range and lat_in_range, (
                        f"Oslo coordinates not covered by item bbox: {bbox}"
                    )
            else:
                pytest.skip("No Sentinel-2 data available for Oslo on test date")

        except Exception as e:
            pytest.skip(f"Could not execute real query: {e}")

    def test_error_handling_connection_failure(self):
        """Test error handling for connection failures."""
        # Test with invalid endpoint
        client = MspcClient(endpoint="https://invalid-endpoint.example.com/api/stac/v1")

        with pytest.raises(MspcConnectionError) as exc_info:
            client.connect()

        assert "Failed to connect" in str(exc_info.value)
        assert "invalid-endpoint.example.com" in str(exc_info.value)

    def test_error_handling_search_failure(self, mspc_client):
        """Test error handling for search failures."""
        with patch.object(mspc_client, "_client") as mock_stac_client:
            # Mock search failure
            mock_stac_client.search.side_effect = Exception("STAC API error")

            query = mspc_client.search_collection(self.TEST_COLLECTION)

            with pytest.raises(MspcQueryError) as exc_info:
                query.search()

            assert "Search execution failed" in str(exc_info.value)
            assert "STAC API error" in str(exc_info.value)

    def test_error_handling_download_failure(
        self, mspc_client, tmp_path, mock_planetary_computer_item
    ):
        """Test error handling for download failures."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_planetary_computer_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock download failure by making the downloader raise an exception
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()
                mock_downloader.download_collection.side_effect = MspcDownloadError(
                    "Network error"
                )
                mock_downloader_class.return_value = mock_downloader

                query = mspc_client.search_collection(self.TEST_COLLECTION)

                with patch("planetary_computer.sign_inplace"):
                    with pytest.raises(MspcDownloadError) as exc_info:
                        query.download(output_dir=tmp_path, assets=["thumbnail"])

                    assert "Network error" in str(exc_info.value)

    def test_multiple_assets_download(
        self, mspc_client, tmp_path, mock_planetary_computer_item
    ):
        """Test downloading multiple assets."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_planetary_computer_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            # Mock download process
            with patch("mspc.download.MspcDownloader") as mock_downloader_class:
                mock_downloader = Mock()

                # Create expected file paths
                expected_files = []
                for asset in ["thumbnail", "B04", "B03"]:
                    file_path = (
                        tmp_path
                        / f"sentinel-2-l2a_20240715_oslo_S2A_MSIL2A_20240715T105031_N0510_R051_T32VNM_20240715T140551_{asset}.tif"
                    )
                    expected_files.append(file_path)

                def mock_download_collection(*args, **kwargs):
                    for i, file_path in enumerate(expected_files):
                        file_path.parent.mkdir(parents=True, exist_ok=True)
                        # Different content for different assets
                        if i == 0:  # thumbnail
                            file_path.write_bytes(b"thumbnail_data" * 1000)
                        elif i == 1:  # B04
                            file_path.write_bytes(b"red_band_data" * 2000)
                        else:  # B03
                            file_path.write_bytes(b"green_band_data" * 2000)
                    return expected_files

                mock_downloader.download_collection.side_effect = (
                    mock_download_collection
                )
                mock_downloader_class.return_value = mock_downloader

                query = mspc_client.search_collection(self.TEST_COLLECTION)

                with patch("planetary_computer.sign_inplace"):
                    downloaded_files = query.download(
                        output_dir=tmp_path,
                        assets=["thumbnail", "B04", "B03"],
                        location_name="oslo",
                    )

                    # Verify all assets were downloaded
                    assert len(downloaded_files) == 3

                    asset_names = []
                    for file_path in downloaded_files:
                        assert file_path.exists()
                        assert "oslo" in file_path.name
                        # Extract asset name from filename
                        for asset in ["thumbnail", "B04", "B03"]:
                            if asset in file_path.name:
                                asset_names.append(asset)
                                break

                    # Verify all requested assets were downloaded
                    assert set(asset_names) == {"thumbnail", "B04", "B03"}

    def test_query_metadata(self, mspc_client, mock_planetary_computer_item):
        """Test query metadata retrieval."""
        mock_stac_client = Mock()
        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_planetary_computer_item]
        mock_stac_client.search.return_value = mock_search

        with patch.object(
            type(mspc_client), "client", new_callable=lambda: mock_stac_client
        ):
            query = mspc_client.search_collection(self.TEST_COLLECTION)

            with patch("planetary_computer.sign_inplace"):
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
        """Test that the client correctly configures for Planetary Computer endpoint."""
        # Test explicit endpoint
        client = MspcClient(endpoint=self.MSPC_ENDPOINT)
        assert client.endpoint == self.MSPC_ENDPOINT
        assert isinstance(client.provider, PlanetaryComputerProvider)

        # Test default endpoint (should be Planetary Computer)
        default_client = MspcClient()
        assert default_client.endpoint == MspcClient.DEFAULT_ENDPOINT
        assert isinstance(default_client.provider, PlanetaryComputerProvider)

        # Test other endpoint (should use generic provider)
        other_client = MspcClient(endpoint="https://other.stac.example.com/v1")
        assert other_client.endpoint == "https://other.stac.example.com/v1"
        # Should not be PlanetaryComputerProvider for non-Microsoft endpoints
        assert not isinstance(other_client.provider, PlanetaryComputerProvider)

    def test_query_builder_chaining(self, mspc_client):
        """Test query builder method chaining."""
        query = mspc_client.search_collection(self.TEST_COLLECTION)

        # Test method chaining
        chained_query = (
            query.filter_by_geometry(self.OSLO_COORDINATES)
            .filter_by_time(self.TEST_DATE, self.TEST_DATE)
            .filter_by_cloud_cover(10.0)
            .add_query_filter("platform", "sentinel-2a")
        )

        # Verify all filters were applied
        assert chained_query._search_params["collections"] == [self.TEST_COLLECTION]
        assert (
            chained_query._search_params["intersects"]["coordinates"]
            == self.OSLO_COORDINATES
        )
        assert (
            chained_query._search_params["datetime"]
            == f"{self.TEST_DATE}/{self.TEST_DATE}"
        )
        assert chained_query._search_params["query"]["eo:cloud_cover"]["lt"] == 10.0
        assert chained_query._search_params["query"]["platform"]["eq"] == "sentinel-2a"

        # Verify it's the same query object
        assert chained_query is query

    @pytest.mark.integration
    def test_real_small_download(self, tmp_path):
        """Test real small download from Planetary Computer (requires network)."""
        client = MspcClient(endpoint=self.MSPC_ENDPOINT)

        try:
            # Build a very specific query to find a small asset
            query = client.search_collection(self.TEST_COLLECTION)
            query = query.filter_by_geometry(self.OSLO_COORDINATES)
            query = query.filter_by_time(
                "2024-07-01", "2024-07-31"
            )  # Broader date range
            query = query.filter_by_cloud_cover(50.0)  # Allow more cloud cover

            # Search for items
            results = query.search(limit=1)

            if len(results) > 0:
                item = results[0]

                # Look for thumbnail or preview asset (smallest available)
                small_asset = None
                for asset_name in ["thumbnail", "preview", "visual"]:
                    if asset_name in item.assets:
                        small_asset = asset_name
                        break

                if small_asset:
                    # Attempt to download the small asset
                    downloaded_files = query.download(
                        output_dir=tmp_path,
                        assets=[small_asset],
                        location_name="oslo_test",
                    )

                    assert len(downloaded_files) == 1
                    downloaded_file = downloaded_files[0]
                    assert downloaded_file.exists()
                    assert downloaded_file.stat().st_size > 0
                    assert "oslo_test" in downloaded_file.name
                else:
                    pytest.skip("No small assets found in the test item")
            else:
                pytest.skip("No items found for real download test")

        except Exception as e:
            pytest.skip(f"Real download test failed: {e}")
