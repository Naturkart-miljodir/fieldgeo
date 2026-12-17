"""Mock factories for creating test products and responses."""

from datetime import datetime
from unittest.mock import Mock

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


def create_mock_cdse_product(
    product_id: str = "TEST_PRODUCT",
    collection: str = "TEST",
    product_type: str = "TEST_TYPE",
    platform: str = "TEST_PLATFORM",
    instrument: str = "TEST_INSTRUMENT",
    processing_level: str = "Level-1",
    bbox: BoundingBox | None = None,
    sensing_time: datetime | None = None,
    file_size: int = 1024000,
    download_url: str = "https://example.com/test.zip",
    checksum: str = "abc123",
    **kwargs,
) -> CDSEProduct:
    """Create a mock CDSE product for testing."""
    if bbox is None:
        bbox = BoundingBox(west=0.0, south=0.0, east=1.0, north=1.0)

    if sensing_time is None:
        sensing_time = datetime(2024, 1, 1, 12, 0, 0)

    geometry = {
        "type": "Polygon",
        "coordinates": [
            [
                [bbox.west, bbox.south],
                [bbox.east, bbox.south],
                [bbox.east, bbox.north],
                [bbox.west, bbox.north],
                [bbox.west, bbox.south],
            ]
        ],
    }

    return CDSEProduct(
        id=product_id,
        collection=collection,
        title=f"{product_type} {product_id}",
        description=f"Test {product_type} product",
        geometry=geometry,
        properties={"datetime": sensing_time.isoformat() + "Z"},
        assets={
            "data": CDSEAsset(
                href=download_url,
                title="Test Data",
                media_type="application/zip",
            )
        },
        download_url=download_url,
        file_size=file_size,
        checksum=checksum,
        processing_level=processing_level,
        platform=platform,
        instrument=instrument,
        product_type=product_type,
        sensing_time=sensing_time,
        **kwargs,
    )


def create_mock_sentinel1_product(
    product_id: str = "S1A_IW_GRDH_1SDV_20240101T120000_20240101T120025_051234_062F0E_1234",
    **kwargs,
) -> CDSEProduct:
    """Create a mock Sentinel-1 product for testing."""
    # Set defaults but allow overrides
    defaults = {
        "collection": "SENTINEL-1",
        "product_type": "GRD",
        "platform": "Sentinel-1A",
        "instrument": "C-SAR",
        "processing_level": "Level-1",
    }
    # Update defaults with any provided kwargs
    defaults.update(kwargs)

    return create_mock_cdse_product(
        product_id=product_id,
        **defaults,
    )


def create_mock_cop_dem_product(
    product_id: str = "COP-DEM_GLO-30_DTED_N45_00_E006_00",
    **kwargs,
) -> CDSEProduct:
    """Create a mock COP-DEM product for testing."""
    defaults = {
        "collection": "COP-DEM",
        "product_type": "DTED",
        "platform": "COP-DEM",
        "instrument": "WorldDEM",
        "processing_level": "Level-1",
        "download_url": "https://example.com/test.dt2",
        "file_size": 2048000,
    }
    defaults.update(kwargs)

    return create_mock_cdse_product(
        product_id=product_id,
        **defaults,
    )


def create_mock_s2glc_product(
    product_id: str = "S2GLC_LC_EUROPE_10m_2017_v1.0.0",
    **kwargs,
) -> CDSEProduct:
    """Create a mock S2GLC product for testing."""
    defaults = {
        "collection": "S2GLC",
        "product_type": "S2GLC_LC",
        "platform": "SENTINEL-2",
        "instrument": "MSI",
        "processing_level": "LEVEL3",
        "download_url": "https://example.com/test.tif",
        "file_size": 2345678901,
    }
    defaults.update(kwargs)

    return create_mock_cdse_product(
        product_id=product_id,
        **defaults,
    )


def create_mock_stac_asset(
    href: str = "https://example.com/test.zip",
    media_type: str = "application/zip",
    title: str = "Test Asset",
    file_size: int = 1024000,
    roles: list[str] | None = None,
) -> Mock:
    """Create a mock STAC asset."""
    if roles is None:
        roles = ["data"]

    return Mock(
        href=href,
        type=media_type,
        title=title,
        file_size=file_size,
        roles=roles,
    )


def create_mock_response(products: list[CDSEProduct]) -> Mock:
    """Create a mock response with products."""
    mock_response = Mock()
    mock_response.products = products
    return mock_response
