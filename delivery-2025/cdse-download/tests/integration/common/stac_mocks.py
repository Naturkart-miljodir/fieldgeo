"""STAC response mocking utilities."""

from unittest.mock import Mock

from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox

from .mock_factories import create_mock_stac_asset


def create_mock_stac_item(
    item_id: str = "TEST_ITEM",
    collection: str = "TEST",
    geometry: dict | None = None,
    bbox: list[float] | None = None,
    properties: dict | None = None,
    assets: dict | None = None,
    **kwargs,
) -> STACItem:
    """Create a mock STAC item."""
    if geometry is None:
        geometry = {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        }

    if bbox is None:
        bbox = [0, 0, 1, 1]

    if properties is None:
        properties = {
            "datetime": "2024-01-01T12:00:00Z",
            "platform": "TEST_PLATFORM",
            "instruments": ["TEST_INSTRUMENT"],
            "product_type": "TEST_TYPE",
            "processing:level": "Level-1",
        }

    if assets is None:
        assets = {
            "data": create_mock_stac_asset(),
        }

    return STACItem(
        id=item_id,
        type="Feature",
        geometry=geometry,
        bbox=bbox,
        properties=properties,
        assets=assets,
        collection=collection,
        links=[],
        **kwargs,
    )


def create_mock_stac_collection(
    features: list[STACItem] | None = None,
    links: list | None = None,
    context: dict | None = None,
) -> STACItemCollection:
    """Create a mock STAC item collection."""
    if features is None:
        features = []

    if links is None:
        links = []

    if context is None:
        context = {}

    return STACItemCollection(
        type="FeatureCollection",
        features=features,
        links=links,
        context=context,
    )


def create_mock_stac_response_with_products(
    product_ids: list[str],
    collection: str = "TEST",
    **item_kwargs,
) -> STACItemCollection:
    """Create a mock STAC response with multiple products."""
    features = []
    for product_id in product_ids:
        item = create_mock_stac_item(
            item_id=product_id,
            collection=collection,
            **item_kwargs,
        )
        features.append(item)

    return create_mock_stac_collection(features=features)


def create_cop_dem_stac_item(
    item_id: str = "COP-DEM_GLO-30-DGED_N45E002_100_01",
    resolution: str = "30m",
    coverage: str = "global",
    format_type: str = "dged",
    grid_id: str = "N45E002",
    **kwargs,
) -> STACItem:
    """Create a mock COP-DEM STAC item."""
    # Determine product type based on coverage
    if coverage == "europe":
        product_type = f"EEA_{resolution.upper().replace('M', '')}_DGED"
    else:
        product_type = f"GLO_{resolution.upper().replace('M', '')}_DGED"

    properties = {
        "datetime": "2023-01-01T00:00:00Z",
        "platform": "COPERNICUS-DEM",
        "instruments": ["SAR"],
        "product_type": product_type,
        "processing:level": "LEVEL3",
        "dem:resolution": resolution,
        "dem:coverage": coverage,
        "dem:format": format_type,
        "dem:grid_id": grid_id,
        "dem:vertical_datum": "EGM2008",
        "dem:horizontal_datum": "WGS84",
        "dem:spatial_reference_system": "EPSG:4326",
        "dem:elevation_min": 0.8,
        "dem:elevation_max": 1247.9,
        "dem:elevation_mean": 456.2,
        "dem:nodata_value": -32768.0,
        "cop-dem:version": "v1.0",
    }

    assets = {
        "data": create_mock_stac_asset(
            href=f"https://catalogue.dataspace.copernicus.eu/download/{item_id}.tif",
            media_type="image/tiff",
            title=f"COP-DEM {coverage.title()} {resolution} {format_type.upper()} {grid_id}",
            file_size=47834567,
            roles=["data", "elevation", "dem"],
        ),
    }

    return create_mock_stac_item(
        item_id=item_id,
        collection=f"cop-dem-{coverage.lower()}-{resolution.lower()}-{format_type.lower()}",
        properties=properties,
        assets=assets,
        **kwargs,
    )


def create_s2glc_stac_item(
    item_id: str = "S2GLC_LC_EUROPE_10m_2017_v1.0.0",
    geographic_scope: str = "europe",
    temporal_period: str = "2017",
    **kwargs,
) -> STACItem:
    """Create a mock S2GLC STAC item."""
    properties = {
        "datetime": "2017-01-01T00:00:00Z",
        "platform": "SENTINEL-2",
        "instruments": ["MSI"],
        "product_type": "S2GLC_LC",
        "processing:level": "LEVEL3",
        "s2glc:geographic_scope": geographic_scope,
        "s2glc:temporal_period": temporal_period,
        "s2glc:land_cover_classes": [
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "13",
        ],
        "gsd": 10,
        "proj:epsg": "EPSG:3035" if geographic_scope == "europe" else "EPSG:2180",
        "file:format": "GeoTIFF",
        "s2glc:version": "v1.0.0",
        "s2glc:classification_accuracy": 0.85,
        "s2glc:training_data_source": "Sentinel-2 L2A",
    }

    assets = {
        "data": create_mock_stac_asset(
            href=f"https://catalogue.dataspace.copernicus.eu/download/{item_id}.tif",
            media_type="image/tiff",
            title=f"S2GLC {geographic_scope.title()} Land Cover 10m {temporal_period}",
            file_size=2345678901,
            roles=["data"],
        ),
    }

    return create_mock_stac_item(
        item_id=item_id,
        collection=f"s2glc-{geographic_scope.lower()}-10m-{temporal_period.lower()}-v1",
        properties=properties,
        assets=assets,
        **kwargs,
    )
