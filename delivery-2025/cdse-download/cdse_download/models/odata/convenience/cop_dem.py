"""COP-DEM-specific OData convenience functions.

This module provides convenience functions for creating OData queries specifically
for COP-DEM (Copernicus Digital Elevation Model) products.
"""

from cdse_download.models.odata.filters import ODataFilter
from cdse_download.models.odata.queries import ODataQuery
from cdse_download.models.odata.convenience.sentinel import create_basic_query
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


def create_cop_dem_filter(
    resolution: str | None = None,
    coverage: str | None = None,
    format_type: str | None = None,
    grid_ids: list[str] | None = None,
    reprocessed: bool | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    elevation_range: tuple[float, float] | None = None,
) -> ODataFilter:
    """Create OData filter for COP-DEM products.

    Args:
        resolution: DEM resolution filter (10m, 30m, 90m)
        coverage: Coverage area filter (europe, global)
        format_type: Format filter (dged, dted, insp)
        grid_ids: Grid ID filters for tile-based access
        reprocessed: Filter for reprocessed versions
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        elevation_range: Elevation range filter (min, max)

    Returns:
        OData filter for COP-DEM products
    """
    filter_obj = ODataFilter()

    # Add basic product type filter for COP-DEM
    filter_obj = filter_obj.add_raw_expression(
        "(ProductType eq 'DEM' or ProductType eq 'COPERNICUS_DEM' or ProductType eq 'COP_DEM' or "
        "contains(ProductType, 'EEA') or contains(ProductType, 'GLO'))"
    )

    # Add resolution filter
    if resolution:
        filter_obj = filter_obj.add_raw_expression(
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'resolution' and att/Value eq '{resolution}')"
        )

    # Add coverage filter
    if coverage:
        filter_obj = filter_obj.add_raw_expression(
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'coverage' and att/Value eq '{coverage}')"
        )

    # Add format filter
    if format_type:
        filter_obj = filter_obj.add_raw_expression(
            f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'format' and att/Value eq '{format_type}')"
        )

    # Add grid ID filters
    if grid_ids:
        # Validate grid IDs format
        from cdse_download.models.cop_dem import COPDEMGridID

        valid_grids = [gid for gid in grid_ids if COPDEMGridID.is_valid_grid_id(gid)]
        if valid_grids:
            grid_conditions = [
                f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'grid_id' and att/Value eq '{gid}')"
                for gid in valid_grids
            ]
            filter_obj = filter_obj.add_raw_expression(
                f"({' or '.join(grid_conditions)})"
            )

    # Add reprocessed filter
    if reprocessed is not None:
        reprocessed_value = "true" if reprocessed else "false"
        filter_obj = filter_obj.add_raw_expression(
            f"Attributes/OData.CSC.BooleanAttribute/any(att:att/Name eq 'reprocessed' and att/Value eq {reprocessed_value})"
        )

    # Add spatial filter
    if bbox:
        filter_obj = filter_obj.bbox(bbox)

    # Add temporal filter
    if temporal_extent:
        filter_obj = filter_obj.temporal(temporal_extent)

    # Add elevation range filter
    if elevation_range:
        min_elev, max_elev = elevation_range
        filter_obj = filter_obj.add_raw_expression(
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'elevation_min' and att/Value ge {min_elev})"
        ).add_raw_expression(
            f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'elevation_max' and att/Value le {max_elev})"
        )

    return filter_obj


def create_cop_dem_european_query(
    format_type: str | None = None,
    bbox: BoundingBox | None = None,
    grid_ids: list[str] | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for European COP-DEM products (10m resolution).

    Args:
        format_type: Format preference (dged, insp)
        bbox: Spatial bounding box
        grid_ids: Specific grid IDs to search
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for European COP-DEM products
    """
    filter_obj = create_cop_dem_filter(
        resolution="10m",
        coverage="europe",
        format_type=format_type,
        grid_ids=grid_ids,
        bbox=bbox,
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )


def create_cop_dem_global_query(
    resolution: str | None = None,
    format_type: str | None = None,
    bbox: BoundingBox | None = None,
    grid_ids: list[str] | None = None,
    reprocessed: bool | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for global COP-DEM products.

    Args:
        resolution: Resolution preference (30m, 90m)
        format_type: Format preference (dged, dted)
        bbox: Spatial bounding box
        grid_ids: Specific grid IDs to search
        reprocessed: Include only reprocessed versions
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for global COP-DEM products
    """
    # Default to 30m if not specified
    if resolution is None:
        resolution = "30m"

    # Validate resolution for global coverage
    if resolution == "10m":
        raise ValueError("10m resolution is only available for European coverage")

    filter_obj = create_cop_dem_filter(
        resolution=resolution,
        coverage="global",
        format_type=format_type,
        grid_ids=grid_ids,
        reprocessed=reprocessed,
        bbox=bbox,
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )


def create_cop_dem_coordinates_query(
    latitude: float,
    longitude: float,
    resolution: str | None = None,
    format_type: str | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for COP-DEM products covering specific coordinates.

    Args:
        latitude: Latitude in decimal degrees (-90 to 90)
        longitude: Longitude in decimal degrees (-180 to 180)
        resolution: Resolution preference
        format_type: Format preference
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for coordinate-based COP-DEM search
    """
    # Import here to avoid circular imports
    from cdse_download.models.cop_dem import COPDEMGridID

    # Validate coordinates
    if not (-90 <= latitude <= 90):
        raise ValueError(f"Invalid latitude: {latitude} (must be -90 to 90)")
    if not (-180 <= longitude <= 180):
        raise ValueError(f"Invalid longitude: {longitude} (must be -180 to 180)")

    # Determine appropriate coverage and resolution based on coordinates
    is_europe = 35 <= latitude <= 72 and -25 <= longitude <= 45

    if resolution is None:
        resolution = "10m" if is_europe else "30m"

    coverage = "europe" if is_europe else "global"

    # Create grid ID from coordinates
    grid_id = COPDEMGridID.from_coordinates(latitude, longitude)

    filter_obj = create_cop_dem_filter(
        resolution=resolution,
        coverage=coverage,
        format_type=format_type,
        grid_ids=[grid_id.grid_id],
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )


def create_cop_dem_bbox_query(
    bbox: BoundingBox,
    resolution: str | None = None,
    format_type: str | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for COP-DEM products covering a bounding box.

    Args:
        bbox: Spatial bounding box
        resolution: Resolution preference
        format_type: Format preference
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for bbox-based COP-DEM search
    """
    # Import here to avoid circular imports
    from cdse_download.models.cop_dem import COPDEMGridID

    # Determine coverage based on bbox location
    is_europe = (
        bbox.south >= 35 and bbox.north <= 72 and bbox.west >= -25 and bbox.east <= 45
    )

    if resolution is None:
        resolution = "10m" if is_europe else "30m"

    coverage = "europe" if is_europe else "global"

    # Generate grid IDs covering the bbox
    grid_ids = []
    lat_start = int(bbox.south)
    lat_end = int(bbox.north) + 1
    lon_start = int(bbox.west)
    lon_end = int(bbox.east) + 1

    for lat in range(lat_start, lat_end):
        for lon in range(lon_start, lon_end):
            try:
                grid_id = COPDEMGridID.from_coordinates(lat, lon)
                grid_ids.append(grid_id.grid_id)
            except ValueError:
                continue  # Skip invalid coordinates

    filter_obj = create_cop_dem_filter(
        resolution=resolution,
        coverage=coverage,
        format_type=format_type,
        grid_ids=grid_ids if grid_ids else None,
        bbox=bbox,
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )
