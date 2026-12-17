"""Shared fixtures for Global Mosaics converter tests.

This module contains reusable test fixtures for testing the GlobalMosaicsConverter class.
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
def sample_s1_monthly_product():
    """Create a sample Sentinel-1 monthly mosaic product for testing."""
    return CDSEProduct(
        id="S1_MONTHLY_BACKSCATTER_VV_VH_20240101_20240131_10KM",
        collection="GLOBAL-MOSAICS",
        title="Sentinel-1 Monthly Backscatter Mosaic VV VH January 2024",
        description="Monthly terrain-corrected backscatter mosaic from Sentinel-1 data",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
            ],
        },
        properties={"datetime": "2024-01-15T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="s1_monthly_backscatter.tif",
                title="Backscatter Mosaic",
                media_type="image/tiff",
            )
        },
        download_url="https://example.com/s1_monthly_backscatter.tif",
        file_size=150000000,
        checksum="s1abc123def456",
        processing_level="LEVEL3",
        platform="SENTINEL-1",
        instrument="SAR",
        product_type="S1_BACKSCATTER",
        sensing_time=datetime(2024, 1, 15, 12, 0, 0),
    )


@pytest.fixture
def sample_s2_quarterly_product():
    """Create a sample Sentinel-2 quarterly cloudless mosaic product for testing."""
    return CDSEProduct(
        id="S2_QUARTERLY_CLOUDLESS_B02_B03_B04_B08_2024Q1_10M",
        collection="GLOBAL-MOSAICS",
        title="Sentinel-2 Quarterly Cloudless Mosaic B02 B03 B04 B08 Q1 2024",
        description="Quarterly cloudless optical mosaic from Sentinel-2 data",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
            ],
        },
        properties={"datetime": "2024-02-15T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="s2_quarterly_cloudless.tif",
                title="Cloudless Mosaic",
                media_type="image/tiff",
            )
        },
        download_url="https://example.com/s2_quarterly_cloudless.tif",
        file_size=200000000,
        checksum="s2xyz789abc123",
        processing_level="LEVEL3",
        platform="SENTINEL-2",
        instrument="MSI",
        product_type="S2_CLOUDLESS",
        sensing_time=datetime(2024, 2, 15, 12, 0, 0),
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
def mock_s1_backscatter_file():
    """Create a mock Sentinel-1 backscatter GeoTIFF file for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        s1_path = Path(temp_dir) / "test_s1_backscatter.tif"

        # Create realistic SAR backscatter data
        width, height = 1000, 800  # 20m resolution test data

        # Create backscatter data with realistic values (in dB)
        # VV polarization - typically ranges from -25 to 5 dB
        vv_data = np.random.normal(-12, 5, (height, width)).astype(np.float32)
        vv_data = np.clip(vv_data, -30, 10)  # Clip to realistic range

        # VH polarization - typically ranges from -30 to -5 dB
        vh_data = np.random.normal(-18, 4, (height, width)).astype(np.float32)
        vh_data = np.clip(vh_data, -35, 0)  # Clip to realistic range

        # Add some spatial patterns (water bodies, urban areas, forests)
        # Water bodies (very low backscatter)
        water_mask = np.zeros((height, width), dtype=bool)
        water_mask[100:150, 200:300] = True
        water_mask[600:650, 700:800] = True
        vv_data[water_mask] = np.random.normal(-22, 2, np.sum(water_mask))
        vh_data[water_mask] = np.random.normal(-28, 2, np.sum(water_mask))

        # Urban areas (high backscatter)
        urban_mask = np.zeros((height, width), dtype=bool)
        urban_mask[300:350, 400:500] = True
        urban_mask[500:530, 600:650] = True
        vv_data[urban_mask] = np.random.normal(-5, 3, np.sum(urban_mask))
        vh_data[urban_mask] = np.random.normal(-12, 3, np.sum(urban_mask))

        # Set up geospatial transform for global coverage (WGS84)
        transform = from_bounds(-180, -90, 180, 90, width, height)

        # Create multi-band GeoTIFF with WGS84 (global coverage)
        with rasterio.open(
            str(s1_path),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=2,
            dtype=rasterio.float32,
            crs=CRS.from_epsg(4326),
            transform=transform,
            nodata=-32768,
        ) as dst:
            dst.write(vv_data, 1)
            dst.write(vh_data, 2)
            dst.set_band_description(1, "VV polarization backscatter")
            dst.set_band_description(2, "VH polarization backscatter")
            dst.update_tags(
                AREA_OR_POINT="Point",
                DATA_TYPE="SAR Backscatter",
                MISSION="Sentinel-1",
                TEMPORAL_FREQUENCY="Monthly",
                MOSAIC_TYPE="Backscatter",
                TERRAIN_CORRECTION="Applied",
            )

        yield s1_path


@pytest.fixture
def mock_s2_cloudless_file():
    """Create a mock Sentinel-2 cloudless GeoTIFF file for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        s2_path = Path(temp_dir) / "test_s2_cloudless.tif"

        # Create realistic optical reflectance data
        width, height = 1200, 1000  # 10m resolution test data

        # Create reflectance data with realistic values (0-10000 scale)
        # B02 (Blue) - typically ranges from 500-3000
        b02_data = np.random.normal(1500, 400, (height, width))
        b02_data = np.clip(b02_data, 0, 10000).astype(np.uint16)

        # B03 (Green) - typically ranges from 800-4000
        b03_data = np.random.normal(2000, 500, (height, width))
        b03_data = np.clip(b03_data, 0, 10000).astype(np.uint16)

        # B04 (Red) - typically ranges from 600-5000
        b04_data = np.random.normal(1800, 600, (height, width))
        b04_data = np.clip(b04_data, 0, 10000).astype(np.uint16)

        # B08 (NIR) - typically ranges from 1000-8000
        b08_data = np.random.normal(4000, 1000, (height, width))
        b08_data = np.clip(b08_data, 0, 10000).astype(np.uint16)

        # Observations count - number of clear observations used in composite
        obs_data = np.random.randint(5, 25, (height, width)).astype(np.uint8)

        # Add some realistic spatial patterns
        # Water bodies (low reflectance in all bands)
        water_mask = np.zeros((height, width), dtype=bool)
        water_mask[200:250, 300:400] = True
        water_mask[700:750, 800:900] = True
        b02_data[water_mask] = np.clip(
            np.random.normal(800, 200, np.sum(water_mask)), 0, 10000
        ).astype(np.uint16)
        b03_data[water_mask] = np.clip(
            np.random.normal(600, 150, np.sum(water_mask)), 0, 10000
        ).astype(np.uint16)
        b04_data[water_mask] = np.clip(
            np.random.normal(400, 100, np.sum(water_mask)), 0, 10000
        ).astype(np.uint16)
        b08_data[water_mask] = np.clip(
            np.random.normal(200, 50, np.sum(water_mask)), 0, 10000
        ).astype(np.uint16)

        # Vegetation (high NIR, moderate visible)
        veg_mask = np.zeros((height, width), dtype=bool)
        veg_mask[400:600, 200:800] = True
        b02_data[veg_mask] = np.clip(
            np.random.normal(1200, 200, np.sum(veg_mask)), 0, 10000
        ).astype(np.uint16)
        b03_data[veg_mask] = np.clip(
            np.random.normal(1800, 300, np.sum(veg_mask)), 0, 10000
        ).astype(np.uint16)
        b04_data[veg_mask] = np.clip(
            np.random.normal(1500, 250, np.sum(veg_mask)), 0, 10000
        ).astype(np.uint16)
        b08_data[veg_mask] = np.clip(
            np.random.normal(6000, 800, np.sum(veg_mask)), 0, 10000
        ).astype(np.uint16)

        # Set up geospatial transform for global coverage (WGS84)
        transform = from_bounds(-180, -90, 180, 90, width, height)

        # Create multi-band GeoTIFF with WGS84 (global coverage)
        with rasterio.open(
            str(s2_path),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=5,
            dtype=rasterio.uint16,
            crs=CRS.from_epsg(4326),
            transform=transform,
            nodata=0,
        ) as dst:
            dst.write(b02_data, 1)
            dst.write(b03_data, 2)
            dst.write(b04_data, 3)
            dst.write(b08_data, 4)
            dst.write(obs_data.astype(np.uint16), 5)
            dst.set_band_description(1, "B02 Blue band (490nm)")
            dst.set_band_description(2, "B03 Green band (560nm)")
            dst.set_band_description(3, "B04 Red band (665nm)")
            dst.set_band_description(4, "B08 NIR band (842nm)")
            dst.set_band_description(5, "Observations count")
            dst.update_tags(
                AREA_OR_POINT="Point",
                DATA_TYPE="Optical Reflectance",
                MISSION="Sentinel-2",
                TEMPORAL_FREQUENCY="Quarterly",
                MOSAIC_TYPE="Cloudless",
                CLOUD_COVERAGE_THRESHOLD="5.0",
            )

        yield s2_path
