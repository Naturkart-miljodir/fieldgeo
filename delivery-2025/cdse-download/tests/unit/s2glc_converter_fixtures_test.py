"""Shared fixtures for S2GLC converter tests.

This module provides common fixtures and test data used across multiple S2GLC converter test modules.
"""

import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def sample_s2glc_product_europe():
    """Create a sample S2GLC Europe product for testing."""
    return CDSEProduct(
        id="S2GLC_LC_EUROPE_2017_10M_V1_0",
        collection="S2GLC",
        title="S2GLC Land Cover Europe 2017",
        description="Sentinel-2 Global Land Cover 10m resolution classification for Europe",
        geometry={
            "type": "Polygon",
            "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
        },
        properties={"datetime": "2017-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_landcover.tif",
                title="Land Cover Data",
                media_type="image/tiff",
            )
        },
        download_url="https://example.com/test_landcover.tif",
        file_size=25000000,
        checksum="lc123def456",
        processing_level="LEVEL3",
        platform="SENTINEL-2",
        instrument="MSI",
        product_type="S2GLC_LC",
        sensing_time=datetime(2017, 6, 15, 12, 0, 0),
    )


@pytest.fixture
def sample_s2glc_product_poland():
    """Create a sample S2GLC Poland product for testing."""
    return CDSEProduct(
        id="S2GLC_LC_POLAND_2019-2021_10M_V1_0",
        collection="S2GLC",
        title="S2GLC Land Cover Poland 2019-2021",
        description="Sentinel-2 Global Land Cover 10m resolution classification for Poland",
        geometry={
            "type": "Polygon",
            "coordinates": [[[14, 49], [24, 49], [24, 55], [14, 55], [14, 49]]],
        },
        properties={"datetime": "2020-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_landcover_poland.tif",
                title="Land Cover Data",
                media_type="image/tiff",
            )
        },
        download_url="https://example.com/test_landcover_poland.tif",
        file_size=35000000,
        checksum="pl456ghi789",
        processing_level="LEVEL3",
        platform="SENTINEL-2",
        instrument="MSI",
        product_type="S2GLC_LC",
        sensing_time=datetime(2020, 6, 15, 12, 0, 0),
    )


@pytest.fixture
def conversion_options():
    """Create conversion options for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield ConversionOptions(
            output_format="COG",
            output_directory=Path(temp_dir),
            overwrite_existing=True,
            preserve_metadata=True,
            compress_output=True,
            validate_output=True,
            cleanup_intermediate=True,
            max_workers=1,
        )


@pytest.fixture
def mock_landcover_file_europe():
    """Create a mock land cover GeoTIFF file for Europe testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        lc_path = Path(temp_dir) / "test_landcover_europe.tif"

        # Create realistic land cover data (13 classes: 1-13)
        width, height = 1000, 1000  # 10m resolution test data

        # Create land cover classification with realistic patterns
        landcover_data = np.zeros((height, width), dtype=np.uint8)

        # Add different land cover classes in spatial patterns
        # Agricultural areas (class 2) in center
        landcover_data[300:700, 300:700] = 2
        # Forest areas (class 4) in upper region
        landcover_data[100:300, :] = 4
        # Urban areas (class 1) in small patches
        landcover_data[400:450, 400:450] = 1
        # Water bodies (class 8) as linear features
        landcover_data[500:520, :] = 8
        # Pastures (class 3) in remaining areas
        landcover_data[landcover_data == 0] = 3

        # Add some sparse vegetation (class 6) and bare areas (class 7)
        landcover_data[800:900, 100:200] = 6
        landcover_data[800:900, 800:900] = 7

        # Set up geospatial transform for Europe (EPSG:3035)
        transform = from_bounds(4000000, 3000000, 4010000, 3010000, width, height)

        # Create GeoTIFF with EPSG:3035 (ETRS89 LAEA Europe)
        with rasterio.open(
            str(lc_path),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=rasterio.uint8,
            crs=CRS.from_epsg(3035),
            transform=transform,
            nodata=255,
        ) as dst:
            dst.write(landcover_data, 1)
            dst.set_band_description(1, "Land Cover Classification")
            dst.update_tags(
                AREA_OR_POINT="Point",
                DATA_TYPE="Land Cover Classification",
                CLASSIFICATION_SCHEME="S2GLC 13-class nomenclature",
            )

        yield lc_path


@pytest.fixture
def mock_landcover_file_poland():
    """Create a mock land cover GeoTIFF file for Poland testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        lc_path = Path(temp_dir) / "test_landcover_poland.tif"

        # Create realistic land cover data for Poland
        width, height = 800, 600  # 10m resolution test data

        # Create land cover classification with Polish landscape patterns
        landcover_data = np.zeros((height, width), dtype=np.uint8)

        # Forest areas (class 4) - Poland has significant forest coverage
        landcover_data[100:200, :] = 4
        landcover_data[400:500, 300:600] = 4
        # Agricultural areas (class 2) - dominant in Poland
        landcover_data[200:400, :] = 2
        # Urban areas (class 1) - cities and towns
        landcover_data[50:100, 200:300] = 1
        landcover_data[450:480, 100:150] = 1
        # Water bodies (class 8) - rivers and lakes
        landcover_data[250:260, :] = 8
        landcover_data[350:370, 500:600] = 8
        # Pastures (class 3) in remaining areas
        landcover_data[landcover_data == 0] = 3

        # Set up geospatial transform for Poland (EPSG:2180)
        transform = from_bounds(500000, 300000, 508000, 306000, width, height)

        # Create GeoTIFF with EPSG:2180 (Poland CS92)
        with rasterio.open(
            str(lc_path),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=rasterio.uint8,
            crs=CRS.from_epsg(2180),
            transform=transform,
            nodata=255,
        ) as dst:
            dst.write(landcover_data, 1)
            dst.set_band_description(1, "Land Cover Classification")
            dst.update_tags(
                AREA_OR_POINT="Point",
                DATA_TYPE="Land Cover Classification",
                CLASSIFICATION_SCHEME="S2GLC 13-class nomenclature",
            )

        yield lc_path
