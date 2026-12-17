"""Shared fixtures for STAC tests."""

from unittest.mock import MagicMock

import pytest

from cdse_download.core.stac import CDSESTACClient


@pytest.fixture
def mock_auth():
    """Mock authentication."""
    auth = MagicMock()
    auth.is_token_valid.return_value = True
    auth.get_auth_headers.return_value = {"Authorization": "Bearer test-token"}
    return auth


@pytest.fixture
def stac_client(mock_auth):
    """Create STAC client with mock auth."""
    return CDSESTACClient(auth=mock_auth)


@pytest.fixture
def mock_landing_page_response():
    """Mock landing page response."""
    return {
        "id": "cdse-stac",
        "title": "CDSE STAC API",
        "description": "STAC API for CDSE",
        "stac_version": "1.0.0",
        "conformsTo": [
            "https://api.stacspec.org/v1.0.0/core",
            "https://api.stacspec.org/v1.0.0/collections",
            "https://api.stacspec.org/v1.0.0/item-search",
        ],
        "links": [
            {
                "rel": "self",
                "href": "https://catalogue.dataspace.copernicus.eu/stac",
                "type": "application/json",
            },
            {
                "rel": "data",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/collections",
                "type": "application/json",
            },
            {
                "rel": "search",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/search",
                "type": "application/json",
                "method": "GET",
            },
        ],
    }


@pytest.fixture
def mock_collection_response():
    """Mock collection response."""
    return {
        "id": "SENTINEL-2",
        "type": "Collection",
        "title": "Sentinel-2 MSI",
        "description": "Sentinel-2 Multi-Spectral Instrument",
        "stac_version": "1.0.0",
        "extent": {
            "spatial": {"bbox": [[-180, -90, 180, 90]]},
            "temporal": {"interval": [["2015-06-23T00:00:00Z", None]]},
        },
        "license": "proprietary",
        "links": [
            {
                "rel": "self",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2",
                "type": "application/json",
            },
            {
                "rel": "items",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2/items",
                "type": "application/json",
            },
        ],
        "providers": [
            {
                "name": "ESA",
                "roles": ["producer"],
                "url": "https://earth.esa.int/eogateway/",
            }
        ],
        "summaries": {
            "constellation": ["Sentinel-2"],
            "platform": ["Sentinel-2A", "Sentinel-2B"],
            "instruments": ["MSI"],
        },
    }


@pytest.fixture
def mock_item_response():
    """Mock item response."""
    return {
        "id": "S2A_MSIL2A_20230101T100319_N0509_R122_T32UPU_20230101T134027",
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [8.999754, 50.000135],
                    [10.852775, 50.000135],
                    [10.852775, 51.000135],
                    [8.999754, 51.000135],
                    [8.999754, 50.000135],
                ]
            ],
        },
        "bbox": [8.999754, 50.000135, 10.852775, 51.000135],
        "properties": {
            "datetime": "2023-01-01T10:03:19.024Z",
            "platform": "Sentinel-2A",
            "constellation": "Sentinel-2",
            "instruments": ["MSI"],
            "gsd": 10.0,
            "processing:level": "L2A",
            "proj:epsg": 32632,
            "eo:cloud_cover": 5.42,
        },
        "assets": {
            "visual": {
                "href": "https://example.com/data.jp2",
                "type": "image/jp2",
                "title": "True color image",
                "roles": ["visual"],
            },
            "metadata": {
                "href": "https://example.com/metadata.xml",
                "type": "application/xml",
                "title": "Product metadata",
                "roles": ["metadata"],
            },
        },
        "collection": "SENTINEL-2",
        "links": [
            {
                "rel": "self",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2/items/S2A_MSIL2A_20230101T100319_N0509_R122_T32UPU_20230101T134027",
                "type": "application/json",
            },
            {
                "rel": "collection",
                "href": "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2",
                "type": "application/json",
            },
        ],
        "stac_version": "1.0.0",
    }
