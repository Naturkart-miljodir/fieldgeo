"""Tests for core AlphaEarth functionality."""

import pytest
from unittest.mock import Mock, patch
from datetime import datetime
import geopandas as gpd
from shapely.geometry import Point

from alphaearth.core import AlphaEarthClient, AlphaEarthQuery


class TestAlphaEarthClient:
    """Test AlphaEarthClient class."""

    @patch("alphaearth.core.load_credentials")
    def test_init(self, mock_load_credentials):
        """Test client initialization."""
        # Mock no credentials for default initialization
        mock_load_credentials.return_value = {}

        client = AlphaEarthClient()
        assert client.project_id is None
        assert not client._authenticated
        assert client._collection is None

        client_with_project = AlphaEarthClient("test-project")
        assert client_with_project.project_id == "test-project"

    @patch("alphaearth.core.ee")
    def test_authenticate_success(self, mock_ee):
        """Test successful authentication."""
        mock_collection = Mock()
        mock_ee.ImageCollection.return_value = mock_collection

        client = AlphaEarthClient("test-project")
        client.authenticate()

        mock_ee.Initialize.assert_called_once_with(project="test-project")
        mock_ee.ImageCollection.assert_called_once_with(
            "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
        )
        assert client._authenticated
        assert client._collection == mock_collection

    @patch("alphaearth.core.ee")
    @patch("alphaearth.core.load_credentials")
    def test_authenticate_no_project(self, mock_load_credentials, mock_ee):
        """Test authentication without project ID."""
        # Mock no credentials
        mock_load_credentials.return_value = {}

        client = AlphaEarthClient()
        client.authenticate()

        mock_ee.Initialize.assert_called_once_with()

    @patch("alphaearth.core.ee")
    def test_authenticate_failure(self, mock_ee):
        """Test authentication failure."""
        mock_ee.Initialize.side_effect = Exception("Auth failed")

        client = AlphaEarthClient()
        with pytest.raises(Exception, match="Auth failed"):
            client.authenticate()

        assert not client._authenticated

    @patch("alphaearth.core.ee")
    def test_filter_by_geometry_not_authenticated(self, mock_ee):
        """Test filtering without authentication."""
        client = AlphaEarthClient()

        with pytest.raises(RuntimeError, match="Must authenticate before querying"):
            client.filter_by_geometry([0, 0])

    @patch("alphaearth.core.ee")
    def test_filter_by_geometry_authenticated(self, mock_ee):
        """Test filtering with authentication."""
        mock_collection = Mock()
        mock_ee.ImageCollection.return_value = mock_collection

        client = AlphaEarthClient()
        client.authenticate()

        query = client.filter_by_geometry([0, 0])
        assert isinstance(query, AlphaEarthQuery)

    @patch("alphaearth.core.ee")
    def test_filter_by_time_not_authenticated(self, mock_ee):
        """Test time filtering without authentication."""
        client = AlphaEarthClient()

        with pytest.raises(RuntimeError, match="Must authenticate before querying"):
            client.filter_by_time("2023-01-01", "2023-12-31")

    @patch("alphaearth.core.ee")
    def test_filter_by_time_authenticated(self, mock_ee):
        """Test time filtering with authentication."""
        mock_collection = Mock()
        mock_ee.ImageCollection.return_value = mock_collection

        client = AlphaEarthClient()
        client.authenticate()

        query = client.filter_by_time("2023-01-01", "2023-12-31")
        assert isinstance(query, AlphaEarthQuery)


class TestAlphaEarthQuery:
    """Test AlphaEarthQuery class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_collection = Mock()
        self.query = AlphaEarthQuery(self.mock_collection)

    def test_init(self):
        """Test query initialization."""
        assert self.query.collection == self.mock_collection
        assert self.query._filters == []

    def test_filter_by_time_string_dates(self):
        """Test time filtering with string dates."""
        self.mock_collection.filterDate.return_value = self.mock_collection

        result = self.query.filter_by_time("2023-01-01", "2023-12-31")

        self.mock_collection.filterDate.assert_called_once_with(
            "2023-01-01", "2023-12-31"
        )
        assert result == self.query
        assert "time_filter_2023-01-01_to_2023-12-31" in self.query._filters

    def test_filter_by_time_datetime_objects(self):
        """Test time filtering with datetime objects."""
        self.mock_collection.filterDate.return_value = self.mock_collection

        start_date = datetime(2023, 1, 1)
        end_date = datetime(2023, 12, 31)

        result = self.query.filter_by_time(start_date, end_date)

        self.mock_collection.filterDate.assert_called_once_with(
            "2023-01-01", "2023-12-31"
        )
        assert result == self.query

    @patch("alphaearth.core.ee")
    def test_filter_by_geometry_point_list(self, mock_ee):
        """Test geometry filtering with point list."""
        mock_geometry = Mock()
        mock_ee.Geometry.Point.return_value = mock_geometry
        self.mock_collection.filterBounds.return_value = self.mock_collection

        result = self.query.filter_by_geometry([10.0, 20.0])

        mock_ee.Geometry.Point.assert_called_once_with([10.0, 20.0])
        self.mock_collection.filterBounds.assert_called_once_with(mock_geometry)
        assert result == self.query
        assert "geometry_filter" in self.query._filters

    @patch("alphaearth.core.ee")
    def test_filter_by_geometry_geojson_dict(self, mock_ee):
        """Test geometry filtering with GeoJSON dict."""
        geojson = {"type": "Point", "coordinates": [10.0, 20.0]}
        mock_geometry = Mock()
        mock_ee.Geometry.return_value = mock_geometry
        self.mock_collection.filterBounds.return_value = self.mock_collection

        result = self.query.filter_by_geometry(geojson)

        mock_ee.Geometry.assert_called_once_with(geojson)
        self.mock_collection.filterBounds.assert_called_once_with(mock_geometry)
        assert result == self.query

    @patch("alphaearth.core.ee")
    def test_filter_by_geometry_geodataframe(self, mock_ee):
        """Test geometry filtering with GeoDataFrame."""
        # Create a simple GeoDataFrame
        gdf = gpd.GeoDataFrame(
            {"col1": ["a"]}, geometry=[Point(10.0, 20.0)], crs="EPSG:4326"
        )

        mock_geometry = Mock()
        mock_ee.Geometry.return_value = mock_geometry
        self.mock_collection.filterBounds.return_value = self.mock_collection

        result = self.query.filter_by_geometry(gdf)

        # Should convert first geometry to GeoJSON format
        expected_geojson = gdf.geometry.iloc[0].__geo_interface__
        mock_ee.Geometry.assert_called_once_with(expected_geojson)
        self.mock_collection.filterBounds.assert_called_once_with(mock_geometry)
        assert result == self.query

    def test_convert_to_ee_geometry_unsupported(self):
        """Test unsupported geometry format."""
        with pytest.raises(ValueError, match="Unsupported geometry format"):
            self.query._convert_to_ee_geometry("invalid")

    @patch("alphaearth.core.ee")
    @patch("alphaearth.core.Path")
    def test_download_no_images(self, mock_path, mock_ee):
        """Test download when no images are found."""
        # Mock collection info with no features
        self.mock_collection.getInfo.return_value = {"features": []}
        mock_path.return_value.mkdir = Mock()

        result = self.query.download("/tmp/test")

        assert result == []

    @patch("alphaearth.core.ee")
    @patch("alphaearth.core.Path")
    @patch("alphaearth.core.datetime")
    def test_download_with_images(self, mock_datetime, mock_path, mock_ee):
        """Test download with available images."""
        # Mock collection info with one feature
        mock_feature = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "properties": {"system:time_start": 1672531200000},  # 2023-01-01
        }
        self.mock_collection.getInfo.return_value = {"features": [mock_feature]}

        # Mock Path operations
        mock_output_path = Mock()
        mock_path.return_value = mock_output_path
        mock_output_path.mkdir = Mock()
        mock_output_path.__truediv__ = Mock(return_value=Mock())

        # Mock datetime conversion
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "20230101"

        # Mock Earth Engine image and export
        mock_image = Mock()
        mock_task = Mock()
        mock_ee.Image.return_value = mock_image
        mock_ee.batch.Export.image.toDrive.return_value = mock_task

        # Mock metadata retrieval for tiling prefix generation
        mock_metadata = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "spatial": {
                "projection": {"crs": "EPSG:32610"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [-120.0, 35.0],
                            [-119.0, 35.0],
                            [-119.0, 36.0],
                            [-120.0, 36.0],
                            [-120.0, 35.0],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        # Mock get_detailed_metadata method
        self.query.get_detailed_metadata = Mock(return_value=mock_metadata)

        result = self.query.download("/tmp/test", "test_prefix")

        # Verify export was called
        mock_ee.batch.Export.image.toDrive.assert_called_once()
        mock_task.start.assert_called_once()
        assert len(result) == 1

        # Verify metadata was fetched for tiling prefix
        self.query.get_detailed_metadata.assert_called_once_with(
            "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id"
        )

    @patch("alphaearth.core.ee")
    @patch("alphaearth.core.Path")
    @patch("alphaearth.core.datetime")
    def test_download_dry_run(self, mock_datetime, mock_path, mock_ee):
        """Test download with dry-run mode (no task.start() called)."""
        # Mock collection info with one feature
        mock_feature = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "properties": {"system:time_start": 1672531200000},  # 2023-01-01
        }
        self.mock_collection.getInfo.return_value = {"features": [mock_feature]}

        # Mock Path operations
        mock_output_path = Mock()
        mock_path.return_value = mock_output_path
        mock_output_path.mkdir = Mock()
        mock_output_path.__truediv__ = Mock(return_value=Mock())

        # Mock datetime conversion
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "20230101"

        # Mock Earth Engine image and export
        mock_image = Mock()
        mock_task = Mock()
        mock_ee.Image.return_value = mock_image
        mock_ee.batch.Export.image.toDrive.return_value = mock_task

        # Mock metadata retrieval for tiling prefix generation
        mock_metadata = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "spatial": {
                "projection": {"crs": "EPSG:32633"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [15.0, 56.150115],
                            [17.743298, 56.150115],
                            [17.743298, 57.650138],
                            [15.0, 57.650138],
                            [15.0, 56.150115],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        # Mock get_detailed_metadata method
        self.query.get_detailed_metadata = Mock(return_value=mock_metadata)

        # Test dry-run mode
        result = self.query.download(
            "/tmp/test", "test_prefix", use_s2_grids=False, dry_run=True
        )

        # Verify export task was created but NOT started
        mock_ee.batch.Export.image.toDrive.assert_not_called()
        mock_task.start.assert_not_called()

        # Should still return file paths
        assert len(result) == 1

        # Verify metadata was still fetched for tiling prefix
        self.query.get_detailed_metadata.assert_called_once_with(
            "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id"
        )

    @patch("alphaearth.core.ee")
    @patch("alphaearth.core.Path")
    @patch("alphaearth.core.datetime")
    def test_download_with_tiling_prefix(self, mock_datetime, mock_path, mock_ee):
        """Test download generates correct filenames with tiling prefixes."""
        # Mock collection info with one feature
        mock_feature = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "properties": {"system:time_start": 1672531200000},  # 2023-01-01
        }
        self.mock_collection.getInfo.return_value = {"features": [mock_feature]}

        # Mock Path operations with MagicMock to support __truediv__
        from unittest.mock import MagicMock

        mock_output_path = MagicMock()
        mock_path.return_value = mock_output_path
        mock_output_path.mkdir = Mock()

        # Create a mock Path object for the filename
        mock_file_path = MagicMock()
        mock_output_path.__truediv__.return_value = mock_file_path

        # Mock datetime conversion
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "20230101"

        # Mock metadata retrieval for tiling prefix generation
        mock_metadata = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image_id",
            "spatial": {
                "projection": {"crs": "EPSG:32633"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [15.0, 56.150115],
                            [17.743298, 56.150115],
                            [17.743298, 57.650138],
                            [15.0, 57.650138],
                            [15.0, 56.150115],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        # Mock get_detailed_metadata method
        self.query.get_detailed_metadata = Mock(return_value=mock_metadata)

        # Test with numerical grids (should generate 33N561 based on the bounds)
        result = self.query.download(
            "/tmp/test", "test_prefix", use_s2_grids=False, dry_run=True
        )

        # Verify the filename was created with tiling prefix
        # Should be called with "test_prefix_33N561_20230101.tif"
        mock_output_path.__truediv__.assert_called_with(
            "test_prefix_33N561_20230101.tif"
        )
        assert len(result) == 1

    @patch("alphaearth.core.ee")
    def test_get_detailed_metadata(self, mock_ee):
        """Test getting detailed metadata for an image."""
        image_id = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image"

        # Mock image and metadata
        mock_image = Mock()
        mock_ee.Image.return_value = mock_image

        mock_image.getInfo.return_value = {
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0", "system:asset_size": 12345},
        }

        # Mock projection info
        mock_projection = Mock()
        mock_image.select.return_value.projection.return_value = mock_projection
        mock_projection.getInfo.return_value = {
            "crs": "EPSG:32610",
            "transform": [10, 0, 500000, 0, -10, 4000000],
        }
        mock_projection.nominalScale.return_value.getInfo.return_value = 10.0

        # Mock geometry bounds
        mock_geometry = Mock()
        mock_bounds = Mock()
        mock_image.geometry.return_value = mock_geometry
        mock_geometry.bounds.return_value = mock_bounds
        mock_bounds.getInfo.return_value = {
            "coordinates": [
                [
                    [-120.0, 35.0],
                    [-119.0, 35.0],
                    [-119.0, 36.0],
                    [-120.0, 36.0],
                    [-120.0, 35.0],
                ]
            ]
        }

        metadata = self.query.get_detailed_metadata(image_id)

        assert metadata["id"] == image_id
        assert len(metadata["bands"]) == 1
        assert metadata["bands"][0]["id"] == "A00"
        assert metadata["spatial"]["projection"]["crs"] == "EPSG:32610"
        assert metadata["spatial"]["scale"] == 10.0
        assert "bounds" in metadata["spatial"]

    @patch("alphaearth.core.ee")
    def test_get_detailed_metadata_error(self, mock_ee):
        """Test getting detailed metadata when spatial info fails."""
        image_id = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image"

        # Mock image
        mock_image = Mock()
        mock_ee.Image.return_value = mock_image

        mock_image.getInfo.return_value = {
            "bands": [{"id": "A00"}],
            "properties": {"system:version": "1.0"},
        }

        # Mock projection error
        mock_image.select.return_value.projection.side_effect = Exception(
            "Projection error"
        )

        metadata = self.query.get_detailed_metadata(image_id)

        assert metadata["id"] == image_id
        assert "error" in metadata["spatial"]
        assert "Projection error" in metadata["spatial"]["error"]

    def test_format_verbose_metadata(self):
        """Test formatting verbose metadata for display."""
        metadata = {
            "id": "test_image",
            "spatial": {
                "projection": {"crs": "EPSG:32610"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [-120.0, 35.0],
                            [-119.0, 35.0],
                            [-119.0, 36.0],
                            [-120.0, 36.0],
                            [-120.0, 35.0],
                        ]
                    ]
                },
            },
            "bands": [
                {"id": "A00", "data_type": {"type": "float"}},
                {"id": "A01", "data_type": {"type": "float"}},
            ],
            "properties": {"system:version": "1.0", "system:asset_size": 12345},
        }

        formatted = self.query.format_verbose_metadata(metadata)

        assert "Projection: 10N" in formatted
        assert "CRS: EPSG:32610" in formatted
        assert "Block ID: 10N350" in formatted
        assert "Scale: 10.0m" in formatted
        assert "Bounds:" in formatted
        assert "Bands: 2" in formatted
        assert "system:version: 1.0" in formatted

    def test_format_verbose_metadata_with_error(self):
        """Test formatting verbose metadata when there's a spatial error."""
        metadata = {
            "id": "test_image",
            "spatial": {"error": "Could not retrieve projection"},
            "bands": [],
            "properties": {},
        }

        formatted = self.query.format_verbose_metadata(metadata)

        assert "Spatial Info: Error - Could not retrieve projection" in formatted

    def test_epsg_to_utm_zone(self):
        """Test EPSG code to UTM zone conversion."""
        from alphaearth.core import epsg_to_utm_zone

        # Northern hemisphere tests
        assert epsg_to_utm_zone("EPSG:32601") == "01N"
        assert epsg_to_utm_zone("32609") == "09N"
        assert epsg_to_utm_zone("EPSG:32633") == "33N"
        assert epsg_to_utm_zone("32660") == "60N"

        # Southern hemisphere tests
        assert epsg_to_utm_zone("EPSG:32701") == "01S"
        assert epsg_to_utm_zone("32709") == "09S"
        assert epsg_to_utm_zone("EPSG:32740") == "40S"
        assert epsg_to_utm_zone("32760") == "60S"

        # Non-UTM codes should return original
        assert epsg_to_utm_zone("EPSG:4326") == "EPSG:4326"
        assert epsg_to_utm_zone("invalid") == "invalid"

    def test_generate_short_name_numerical(self):
        """Test numerical short name generation."""
        from alphaearth.core import generate_short_name

        # Test bounds for the original example
        bounds = {
            "coordinates": [
                [
                    [15.0, 56.150115],
                    [17.743298, 56.150115],
                    [17.743298, 57.650138],
                    [15.0, 57.650138],
                    [15.0, 56.150115],
                ]
            ]
        }

        # Test numerical mode (extent ~1.5 degrees -> 3 digits, 10x scaling)
        result = generate_short_name("EPSG:32633", bounds, use_s2_grids=False)
        assert result == "33N561"  # int(56.150115 * 10) = 561

        # Test different extents
        # Large extent (>10 degrees) -> 2 digits, 1x scaling
        large_bounds = {
            "coordinates": [
                [[15.0, 50.0], [25.0, 50.0], [25.0, 65.0], [15.0, 65.0], [15.0, 50.0]]
            ]
        }
        result = generate_short_name("EPSG:32633", large_bounds, use_s2_grids=False)
        assert result == "33N50"  # int(50.0 * 1) = 50

        # Small extent (0.1-1 degrees) -> 4 digits, 100x scaling
        small_bounds = {
            "coordinates": [
                [[15.0, 56.0], [15.2, 56.0], [15.2, 56.5], [15.0, 56.5], [15.0, 56.0]]
            ]
        }
        result = generate_short_name("EPSG:32633", small_bounds, use_s2_grids=False)
        assert result == "33N5600"  # int(56.0 * 100) = 5600

    @patch("alphaearth.core.mgrs.MGRS")
    def test_bounds_to_s2_tiles(self, mock_mgrs_class):
        """Test conversion of bounds to S2 tiles."""
        from alphaearth.core import bounds_to_s2_tiles

        # Mock MGRS instance and conversion
        mock_mgrs = Mock()
        mock_mgrs_class.return_value = mock_mgrs
        mock_mgrs.toMGRS.return_value = "33UMG1234567890"  # Full MGRS coordinate

        bounds = {
            "coordinates": [
                [[15.0, 56.0], [16.0, 56.0], [16.0, 57.0], [15.0, 57.0], [15.0, 56.0]]
            ]
        }

        result = bounds_to_s2_tiles(bounds, "33N")

        # Should sample multiple points and find tiles
        assert mock_mgrs.toMGRS.call_count > 0
        assert isinstance(result, list)
        # Should return zone + 3 letters format
        if result:
            assert len(result[0]) == 5  # e.g., "33UMG"

    @patch("alphaearth.core.get_best_s2_tile")
    def test_generate_short_name_s2_mode(self, mock_get_s2_tile):
        """Test S2 grid mode short name generation."""
        from alphaearth.core import generate_short_name

        # Test with large extent for S2 mode
        large_bounds = {
            "coordinates": [
                [[15.0, 56.0], [16.0, 56.0], [16.0, 57.5], [15.0, 57.5], [15.0, 56.0]]
            ]
        }

        # Mock S2 tile return
        mock_get_s2_tile.return_value = "33UMG"

        result = generate_short_name("EPSG:32633", large_bounds, use_s2_grids=True)
        assert result == "33UMG"  # Should return S2 tile

        # Test with extent too small for S2 (should fallback to numerical)
        small_bounds = {
            "coordinates": [
                [[15.0, 56.0], [15.1, 56.0], [15.1, 56.2], [15.0, 56.2], [15.0, 56.0]]
            ]
        }
        result = generate_short_name("EPSG:32633", small_bounds, use_s2_grids=True)
        assert result == "33N5600"  # Should fallback to numerical (abs(56.0) * 100)

    def test_generate_short_name_southern_hemisphere(self):
        """Test short name generation for Southern Hemisphere."""
        from alphaearth.core import generate_short_name

        # Southern Hemisphere bounds (negative latitudes)
        south_bounds = {
            "coordinates": [
                [
                    [15.0, -21.5],
                    [16.0, -21.5],
                    [16.0, -20.0],
                    [15.0, -20.0],
                    [15.0, -21.5],
                ]
            ]
        }

        # Test numerical mode with Southern Hemisphere
        result = generate_short_name("EPSG:32735", south_bounds, use_s2_grids=False)
        assert result == "35S215"  # abs(-21.5) * 10 = 215, with S hemisphere indicator

        # Test small extent in Southern Hemisphere
        small_south_bounds = {
            "coordinates": [
                [
                    [15.0, -21.0],
                    [15.1, -21.0],
                    [15.1, -20.8],
                    [15.0, -20.8],
                    [15.0, -21.0],
                ]
            ]
        }
        result = generate_short_name(
            "EPSG:32735", small_south_bounds, use_s2_grids=True
        )
        assert (
            result == "35S2100"
        )  # Should fallback to numerical: abs(-21.0) * 100 = 2100

    def test_format_verbose_metadata_with_utm_zones(self):
        """Test verbose metadata formatting with UTM zones and block IDs."""
        metadata = {
            "id": "test_image",
            "spatial": {
                "projection": {"crs": "EPSG:32633"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [15.0, 56.150115],
                            [17.743298, 56.150115],
                            [17.743298, 57.650138],
                            [15.0, 57.650138],
                            [15.0, 56.150115],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        # Test with numerical grids
        formatted = self.query.format_verbose_metadata(metadata, use_s2_grids=False)

        assert "Projection: 33N" in formatted
        assert "CRS: EPSG:32633" in formatted
        assert "Block ID: 33N561" in formatted
        assert "Scale: 10.0m" in formatted
        assert "Bands: 1" in formatted

    @patch("alphaearth.core.get_best_s2_tile")
    def test_format_verbose_metadata_with_s2_grids(self, mock_get_s2_tile):
        """Test verbose metadata formatting with S2 grids."""
        # Mock S2 tile return
        mock_get_s2_tile.return_value = "33UMG"

        # Large extent metadata that should trigger S2 mode
        metadata = {
            "id": "test_image",
            "spatial": {
                "projection": {"crs": "EPSG:32633"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [15.0, 56.0],
                            [17.0, 56.0],
                            [17.0, 58.0],
                            [15.0, 58.0],
                            [15.0, 56.0],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        # Test with S2 grids enabled
        formatted = self.query.format_verbose_metadata(metadata, use_s2_grids=True)

        assert "Projection: 33N" in formatted
        assert "CRS: EPSG:32633" in formatted
        assert "Block ID: 33UMG" in formatted  # Should show S2 format
        assert "Scale: 10.0m" in formatted
        assert "Bands: 1" in formatted
