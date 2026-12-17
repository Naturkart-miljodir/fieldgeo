"""Integration tests for COP-DEM grid ID functionality."""

import pytest

from cdse_download.models.cop_dem import COPDEMGridID
from cdse_download.models.types import BoundingBox


class TestCOPDEMGridIDIntegration:
    """Integration tests for COP-DEM grid ID functionality."""

    def test_grid_id_creation_and_validation(self):
        """Test COP-DEM grid ID creation and validation."""
        # Valid grid IDs
        grid_id = COPDEMGridID("N60E010")
        assert grid_id.grid_id == "N60E010"
        assert grid_id.latitude_hemisphere == "N"
        assert grid_id.longitude_hemisphere == "E"
        assert grid_id.latitude_value == 60
        assert grid_id.longitude_value == 10
        assert grid_id.latitude_degrees == 60.0
        assert grid_id.longitude_degrees == 10.0

        # Test southern/western hemisphere
        grid_id = COPDEMGridID("S30W120")
        assert grid_id.latitude_degrees == -30.0
        assert grid_id.longitude_degrees == -120.0

        # Test invalid grid ID
        with pytest.raises(ValueError, match="Invalid COP-DEM grid ID format"):
            COPDEMGridID("INVALID")

    def test_grid_id_from_coordinates(self):
        """Test creating grid ID from coordinates."""
        # Positive coordinates
        grid_id = COPDEMGridID.from_coordinates(60.5, 10.5)
        assert grid_id.grid_id == "N60E010"

        # Negative coordinates
        grid_id = COPDEMGridID.from_coordinates(-30.7, -120.2)
        assert grid_id.grid_id == "S30W120"

        # Edge case: zero coordinates
        grid_id = COPDEMGridID.from_coordinates(0.0, 0.0)
        assert grid_id.grid_id == "N00E000"

        # Invalid coordinates
        with pytest.raises(ValueError, match="Invalid latitude"):
            COPDEMGridID.from_coordinates(95.0, 10.0)

        with pytest.raises(ValueError, match="Invalid longitude"):
            COPDEMGridID.from_coordinates(60.0, 185.0)

    def test_grid_id_tile_bounds(self):
        """Test getting tile bounds from grid ID."""
        # Northern/Eastern hemisphere
        grid_id = COPDEMGridID("N60E010")
        bounds = grid_id.get_tile_bounds()
        assert bounds.west == 10.0
        assert bounds.south == 60.0
        assert bounds.east == 11.0
        assert bounds.north == 61.0

        # Southern/Western hemisphere
        grid_id = COPDEMGridID("S30W120")
        bounds = grid_id.get_tile_bounds()
        assert bounds.west == -121.0
        assert bounds.south == -31.0
        assert bounds.east == -120.0
        assert bounds.north == -30.0

    def test_grid_id_to_dict(self):
        """Test converting grid ID to dictionary."""
        grid_id = COPDEMGridID("N60E010")
        grid_dict = grid_id.to_dict()

        assert grid_dict["grid_id"] == "N60E010"
        assert grid_dict["latitude_hemisphere"] == "N"
        assert grid_dict["longitude_hemisphere"] == "E"
        assert grid_dict["latitude_value"] == 60
        assert grid_dict["longitude_value"] == 10
        assert grid_dict["latitude_degrees"] == 60.0
        assert grid_dict["longitude_degrees"] == 10.0
        assert "tile_bounds" in grid_dict
