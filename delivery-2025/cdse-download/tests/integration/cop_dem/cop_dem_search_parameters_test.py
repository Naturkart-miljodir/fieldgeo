"""Integration tests for COP-DEM search parameters and convenience functions."""

import pytest

from cdse_download.models.cop_dem import COPDEMCoverage, COPDEMFormat, COPDEMResolution
from cdse_download.models.cop_dem import (
    create_cop_dem_bbox_search,
    create_cop_dem_coordinates_search,
)
from cdse_download.models.cop_dem import (
    create_cop_dem_european_search,
    create_cop_dem_global_search,
)
from cdse_download.models.types import BoundingBox


class TestCOPDEMSearchParametersIntegration:
    """Integration tests for COP-DEM search parameters and convenience functions."""

    def test_create_cop_dem_european_search(self):
        """Test creating European COP-DEM search parameters."""
        # Basic European search
        search_params = create_cop_dem_european_search()
        assert search_params.resolutions == [COPDEMResolution.RES_10M]
        assert search_params.coverages == [COPDEMCoverage.EUROPE]
        assert search_params.formats is None

        # European search with INSP format
        search_params = create_cop_dem_european_search(
            format_type=COPDEMFormat.INSP,
            bbox=BoundingBox(west=10.0, south=60.0, east=11.0, north=61.0),
            grid_ids=["N60E010"],
        )
        assert search_params.formats == [COPDEMFormat.INSP]
        assert search_params.bbox is not None
        assert search_params.grid_ids == ["N60E010"]

    def test_create_cop_dem_global_search(self):
        """Test creating global COP-DEM search parameters."""
        # Basic global search (defaults to 30m)
        search_params = create_cop_dem_global_search()
        assert search_params.resolutions == [COPDEMResolution.RES_30M]
        assert search_params.coverages == [COPDEMCoverage.GLOBAL]

        # Global search with 90m resolution
        search_params = create_cop_dem_global_search(
            resolution=COPDEMResolution.RES_90M,
            format_type=COPDEMFormat.DTED,
            reprocessed_only=False,
        )
        assert search_params.resolutions == [COPDEMResolution.RES_90M]
        assert search_params.formats == [COPDEMFormat.DTED]
        assert search_params.reprocessed_only is False

        # Test invalid 10m for global
        with pytest.raises(
            ValueError, match="10m resolution is only available for European coverage"
        ):
            create_cop_dem_global_search(resolution=COPDEMResolution.RES_10M)

    def test_create_cop_dem_coordinates_search(self):
        """Test creating coordinate-based COP-DEM search parameters."""
        # European coordinates
        search_params = create_cop_dem_coordinates_search(latitude=60.5, longitude=10.5)
        assert search_params.resolutions == [COPDEMResolution.RES_10M]
        assert search_params.coverages == [COPDEMCoverage.EUROPE]
        assert search_params.grid_ids == ["N60E010"]

        # Global coordinates
        search_params = create_cop_dem_coordinates_search(
            latitude=45.5, longitude=-120.5
        )
        assert search_params.resolutions == [COPDEMResolution.RES_30M]
        assert search_params.coverages == [COPDEMCoverage.GLOBAL]
        assert search_params.grid_ids == ["N45W120"]

        # Explicit resolution override
        search_params = create_cop_dem_coordinates_search(
            latitude=45.5,
            longitude=-120.5,
            resolution=COPDEMResolution.RES_90M,
            format_type=COPDEMFormat.DTED,
        )
        assert search_params.resolutions == [COPDEMResolution.RES_90M]
        assert search_params.formats == [COPDEMFormat.DTED]

    def test_create_cop_dem_bbox_search(self):
        """Test creating bounding box-based COP-DEM search parameters."""
        # European bbox
        europe_bbox = BoundingBox(west=10.0, south=60.0, east=12.0, north=62.0)
        search_params = create_cop_dem_bbox_search(bbox=europe_bbox)
        assert search_params.resolutions == [COPDEMResolution.RES_10M]
        assert search_params.coverages == [COPDEMCoverage.EUROPE]
        assert search_params.bbox == europe_bbox
        # Should generate grid IDs for the bbox area
        assert search_params.grid_ids is not None
        assert len(search_params.grid_ids) > 0

        # Global bbox
        global_bbox = BoundingBox(west=-121.0, south=44.0, east=-119.0, north=46.0)
        search_params = create_cop_dem_bbox_search(
            bbox=global_bbox,
            resolution=COPDEMResolution.RES_90M,
            format_type=COPDEMFormat.DTED,
        )
        assert search_params.resolutions == [COPDEMResolution.RES_90M]
        assert search_params.coverages == [COPDEMCoverage.GLOBAL]
        assert search_params.formats == [COPDEMFormat.DTED]
