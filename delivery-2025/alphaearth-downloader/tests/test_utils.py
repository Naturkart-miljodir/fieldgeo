"""Tests for utility functions."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Point, Polygon
import tempfile
import sys

from alphaearth.utils import (
    setup_logging,
    load_geopackage,
    validate_year_format,
    parse_year_range,
    year_to_date_range,
    get_bounds_from_geometry,
)


class TestSetupLogging:
    """Test logging setup function."""

    @patch("alphaearth.utils.logger")
    def test_setup_logging_console_only(self, mock_logger):
        """Test logging setup with console only."""
        setup_logging(None, "INFO")

        # Should remove default handler
        mock_logger.remove.assert_called_once()

        # Should add console handler
        assert mock_logger.add.call_count == 1
        call_args = mock_logger.add.call_args_list[0]
        assert call_args[0][0] == sys.stderr

    @patch("alphaearth.utils.logger")
    def test_setup_logging_with_file(self, mock_logger):
        """Test logging setup with file handler."""
        setup_logging("/tmp/test.log", "DEBUG")

        # Should remove default handler
        mock_logger.remove.assert_called_once()

        # Should add both console and file handlers
        assert mock_logger.add.call_count == 2


class TestLoadGeopackage:
    """Test geopackage loading function."""

    def test_load_geopackage_file_not_found(self):
        """Test loading non-existent file."""
        with pytest.raises(FileNotFoundError, match="Geopackage file not found"):
            load_geopackage("/nonexistent/file.gpkg")

    @patch("alphaearth.utils.gpd.read_file")
    def test_load_geopackage_empty(self, mock_read_file):
        """Test loading empty geopackage."""
        mock_read_file.return_value = gpd.GeoDataFrame()

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            with pytest.raises(ValueError, match="Geopackage contains no geometries"):
                load_geopackage(tmp.name)

    @patch("alphaearth.utils.gpd.read_file")
    def test_load_geopackage_success(self, mock_read_file):
        """Test successful geopackage loading."""
        # Create mock GeoDataFrame
        mock_gdf = gpd.GeoDataFrame(
            {"col1": ["a", "b"]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326"
        )
        mock_gdf.geometry.is_valid.all = Mock(return_value=True)
        mock_read_file.return_value = mock_gdf

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            result = load_geopackage(tmp.name)

        assert len(result) == 2
        mock_read_file.assert_called_once_with(Path(tmp.name))

    @patch("alphaearth.utils.gpd.read_file")
    def test_load_geopackage_invalid_geometries(self, mock_read_file):
        """Test loading geopackage with invalid geometries."""
        # Create mock GeoDataFrame with invalid geometries
        mock_gdf = Mock(spec=gpd.GeoDataFrame)
        mock_gdf.empty = False
        mock_gdf.__len__ = Mock(return_value=1)  # Add __len__ method

        # Set up geometry mock with buffer method
        mock_geometry = Mock()
        mock_geometry.is_valid.all.return_value = False
        mock_buffered_geometry = Mock()
        mock_geometry.buffer.return_value = mock_buffered_geometry
        mock_gdf.geometry = mock_geometry
        mock_gdf.crs = None
        mock_read_file.return_value = mock_gdf

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            result = load_geopackage(tmp.name)

        # Should attempt to fix invalid geometries
        mock_geometry.buffer.assert_called_with(0)

    @patch("alphaearth.utils.gpd.read_file")
    def test_load_geopackage_reproject(self, mock_read_file):
        """Test loading geopackage that needs reprojection."""
        # Create mock GeoDataFrame with non-WGS84 CRS
        mock_gdf = Mock(spec=gpd.GeoDataFrame)
        mock_gdf.empty = False
        mock_gdf.__len__ = Mock(return_value=1)  # Add __len__ method
        mock_gdf.geometry.is_valid.all.return_value = True
        mock_crs = Mock()
        mock_crs.to_epsg.return_value = 3857  # Web Mercator
        mock_gdf.crs = mock_crs
        mock_gdf.to_crs.return_value = mock_gdf
        mock_read_file.return_value = mock_gdf

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            result = load_geopackage(tmp.name)

        # Should reproject to WGS84
        mock_gdf.to_crs.assert_called_once_with(epsg=4326)

    @patch("alphaearth.utils.gpd.read_file")
    def test_load_geopackage_read_error(self, mock_read_file):
        """Test geopackage read error."""
        mock_read_file.side_effect = Exception("Read failed")

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            with pytest.raises(ValueError, match="Failed to load geopackage"):
                load_geopackage(tmp.name)


class TestValidateYearFormat:
    """Test year format validation."""

    def test_valid_year_formats(self):
        """Test valid year formats."""
        valid_years = ["2017", "2018", "2020", "2023", "2024", "2025"]

        for year_str in valid_years:
            assert validate_year_format(year_str), f"Should be valid: {year_str}"

    def test_invalid_year_formats(self):
        """Test invalid year formats."""
        invalid_years = [
            "2016",  # Before dataset range
            "2026",  # After dataset range
            "23",  # Wrong format
            "202",  # Wrong format
            "20230",  # Too long
            "not-a-year",  # Not a number
            "",  # Empty string
            "2023.5",  # Decimal
        ]

        for year_str in invalid_years:
            assert not validate_year_format(year_str), f"Should be invalid: {year_str}"


class TestParseYearRange:
    """Test year range parsing."""

    def test_both_years_specified(self):
        """Test when both start and end years are specified."""
        start, end = parse_year_range("2020", "2023")
        assert start == 2020
        assert end == 2023

    def test_only_start_year(self):
        """Test when only start year is specified."""
        start, end = parse_year_range("2020", None)
        assert start == 2020
        assert end == 2025  # Default to dataset end

    def test_only_end_year(self):
        """Test when only end year is specified."""
        start, end = parse_year_range(None, "2022")
        assert start == 2017  # Default to dataset start
        assert end == 2022

    def test_no_years_specified(self):
        """Test when no years are specified."""
        start, end = parse_year_range(None, None)
        assert start == 2017  # Default to dataset start
        assert end == 2025  # Default to dataset end

    def test_invalid_start_year(self):
        """Test invalid start year."""
        with pytest.raises(ValueError, match="Invalid start year"):
            parse_year_range("2016", "2020")

    def test_invalid_end_year(self):
        """Test invalid end year."""
        with pytest.raises(ValueError, match="Invalid end year"):
            parse_year_range("2020", "2026")

    def test_start_after_end(self):
        """Test start year after end year."""
        with pytest.raises(ValueError, match="Start year .* cannot be after end year"):
            parse_year_range("2023", "2020")


class TestYearToDateRange:
    """Test year to date range conversion."""

    def test_year_to_date_range(self):
        """Test converting year to date range."""
        start_date, end_date = year_to_date_range(2023)
        assert start_date == "2023-01-01"
        assert end_date == "2023-12-31"

    def test_different_years(self):
        """Test different years."""
        start_date, end_date = year_to_date_range(2020)
        assert start_date == "2020-01-01"
        assert end_date == "2020-12-31"


class TestGetBoundsFromGeometry:
    """Test geometry bounds extraction."""

    def test_get_bounds_single_point(self):
        """Test bounds from single point."""
        gdf = gpd.GeoDataFrame(
            {"id": [1]}, geometry=[Point(10.0, 20.0)], crs="EPSG:4326"
        )

        bounds = get_bounds_from_geometry(gdf)

        expected = {"minx": 10.0, "miny": 20.0, "maxx": 10.0, "maxy": 20.0}
        assert bounds == expected

    def test_get_bounds_multiple_geometries(self):
        """Test bounds from multiple geometries."""
        gdf = gpd.GeoDataFrame(
            {"id": [1, 2]},
            geometry=[Point(0.0, 0.0), Point(10.0, 20.0)],
            crs="EPSG:4326",
        )

        bounds = get_bounds_from_geometry(gdf)

        expected = {"minx": 0.0, "miny": 0.0, "maxx": 10.0, "maxy": 20.0}
        assert bounds == expected

    def test_get_bounds_polygon(self):
        """Test bounds from polygon."""
        # Create a simple square polygon
        coords = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]
        polygon = Polygon(coords)

        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[polygon], crs="EPSG:4326")

        bounds = get_bounds_from_geometry(gdf)

        expected = {"minx": 0.0, "miny": 0.0, "maxx": 10.0, "maxy": 10.0}
        assert bounds == expected
