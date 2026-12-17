"""Shared fixtures for S2GLC integration tests."""

import pytest

from cdse_download.collections.s2glc import S2GLCHandler

from .stac_mocks import create_s2glc_stac_item, create_mock_stac_collection


@pytest.fixture
def s2glc_handler():
    """Create S2GLC handler for testing with STAC API."""
    return S2GLCHandler(use_stac=True)


@pytest.fixture
def s2glc_odata_handler():
    """Create S2GLC handler for testing with OData API."""
    return S2GLCHandler(use_stac=False)


@pytest.fixture
def mock_s2glc_europe_stac_response():
    """Mock STAC response for S2GLC Europe products."""
    item = create_s2glc_stac_item(
        item_id="S2GLC_LC_EUROPE_10m_2017_v1.0.0",
        geographic_scope="europe",
        temporal_period="2017",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [
                    [-25, 30],
                    [45, 30],
                    [45, 75],
                    [-25, 75],
                    [-25, 30],
                ]
            ],
        },
        bbox=[-25, 30, 45, 75],
    )
    return create_mock_stac_collection(features=[item])


@pytest.fixture
def mock_s2glc_poland_stac_response():
    """Mock STAC response for S2GLC Poland products."""
    item1 = create_s2glc_stac_item(
        item_id="S2GLC_LC_POLAND_10m_2019_2021_v1.2.0",
        geographic_scope="poland",
        temporal_period="2019-2021",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [
                    [14.0, 49.0],
                    [24.0, 49.0],
                    [24.0, 55.0],
                    [14.0, 55.0],
                    [14.0, 49.0],
                ]
            ],
        },
        bbox=[14.0, 49.0, 24.0, 55.0],
    )

    item2 = create_s2glc_stac_item(
        item_id="S2GLC_LC_POLAND_10m_2020_v1.1.0",
        geographic_scope="poland",
        temporal_period="2020",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [
                    [14.0, 49.0],
                    [24.0, 49.0],
                    [24.0, 55.0],
                    [14.0, 55.0],
                    [14.0, 49.0],
                ]
            ],
        },
        bbox=[14.0, 49.0, 24.0, 55.0],
    )

    # Update properties for different temporal periods
    item1.properties.update(
        {
            "datetime": "2020-07-01T00:00:00Z",
            "s2glc:temporal_period": "2019-2021",
            "s2glc:version": "v1.2.0",
            "s2glc:classification_accuracy": 0.87,
        }
    )

    item2.properties.update(
        {
            "datetime": "2020-01-01T00:00:00Z",
            "s2glc:temporal_period": "2020",
            "s2glc:version": "v1.1.0",
            "s2glc:classification_accuracy": 0.86,
        }
    )

    return create_mock_stac_collection(features=[item1, item2])


@pytest.fixture
def mock_s2glc_collections_list():
    """Mock list of available S2GLC collections for testing."""
    return [
        "S2GLC",
        "s2glc-europe-10m-2017-v1",
        "s2glc-poland-10m-2019-2021-v1",
        "s2glc-poland-10m-2020-v1",
    ]


@pytest.fixture
def s2glc_europe_bbox():
    """Bounding box for S2GLC Europe coverage."""
    from cdse_download.models.types import BoundingBox

    return BoundingBox(west=-25.0, south=30.0, east=45.0, north=75.0)


@pytest.fixture
def s2glc_poland_bbox():
    """Bounding box for S2GLC Poland coverage."""
    from cdse_download.models.types import BoundingBox

    return BoundingBox(west=14.0, south=49.0, east=24.0, north=55.0)


@pytest.fixture
def s2glc_temporal_extent_2017():
    """Temporal extent for S2GLC 2017 data."""
    from datetime import datetime
    from cdse_download.models.types import TemporalExtent

    return TemporalExtent(start=datetime(2017, 1, 1), end=datetime(2017, 12, 31))


@pytest.fixture
def s2glc_temporal_extent_2019_2021():
    """Temporal extent for S2GLC 2019-2021 data."""
    from datetime import datetime
    from cdse_download.models.types import TemporalExtent

    return TemporalExtent(start=datetime(2019, 1, 1), end=datetime(2021, 12, 31))
