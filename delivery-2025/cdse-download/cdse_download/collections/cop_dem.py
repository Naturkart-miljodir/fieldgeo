"""COP-DEM (Copernicus Digital Elevation Model) collection handler for CDSE data products.

This module provides collection-specific handlers for COP-DEM products including:
- EEA-10: European Environment Agency 10m resolution DEM for Europe
- GLO-30: Global 30m resolution DEM
- GLO-90: Global 90m resolution DEM
- Support for DGED (Digital Elevation Grid) and DTED (Digital Terrain Elevation Data) formats
- Support for INSP (Inspector) format for EEA products
- Grid-based spatial filtering capabilities for DEM tile access
"""

import re
from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class COPDEMHandler(CollectionHandler):
    """Handler for COP-DEM (Copernicus Digital Elevation Model) data products.

    COP-DEM provides harmonized digital elevation models derived from the Copernicus
    Programme's WorldDEM-30 and WorldDEM-90 products. It provides elevation data at
    multiple resolutions and coverage areas for topographic mapping and analysis.

    Supported products:
    - EEA-10: 10m resolution DEM covering Europe (European Environment Agency)
    - GLO-30: 30m resolution global DEM
    - GLO-90: 90m resolution global DEM
    - Reprocessed versions with improved quality

    Supported formats:
    - DGED: Digital Elevation Grid format
    - DTED: Digital Terrain Elevation Data format
    - INSP: Inspector format (EEA products only)
    """

    def __init__(
        self,
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        reprocessed: bool = False,
        **kwargs: Any,
    ):
        """Initialize COP-DEM handler.

        Args:
            resolution: DEM resolution ('10m', '30m', '90m')
            coverage: Coverage area ('europe', 'global')
            format_type: Output format ('dged', 'dted', 'insp')
            reprocessed: Use reprocessed version if available
            **kwargs: Additional arguments passed to base handler
        """
        super().__init__(**kwargs)
        self.resolution = resolution
        self.coverage = coverage
        self.format_type = format_type
        self.reprocessed = reprocessed

    @property
    def collection_id(self) -> str:
        """Get the collection identifier based on configuration."""
        return self.get_collection_id_for_configuration(
            resolution=self.resolution,
            coverage=self.coverage,
            format_type=self.format_type,
            reprocessed=self.reprocessed,
        )

    def get_collection_id_for_configuration(
        self,
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        reprocessed: bool = False,
    ) -> str:
        """Get collection ID based on DEM configuration.

        Args:
            resolution: DEM resolution ('10m', '30m', '90m')
            coverage: Coverage area ('europe', 'global')
            format_type: Output format ('dged', 'dted', 'insp')
            reprocessed: Use reprocessed version if available

        Returns:
            Collection ID for the specified configuration
        """
        # Default configuration: Global 30m DGED
        res = resolution or "30m"
        cov = coverage or "global"
        fmt = format_type or "dged"

        # Normalize inputs
        res = res.lower().replace("m", "")
        cov = cov.lower()
        fmt = fmt.lower()

        # Handle special cases and validation
        if res == "10" and cov == "global":
            logger.warning(
                "10m resolution only available for Europe, switching to Europe coverage"
            )
            cov = "europe"

        if fmt == "insp" and cov == "global":
            logger.warning(
                "INSP format only available for Europe, switching to DGED format"
            )
            fmt = "dged"

        # Build collection ID
        if cov == "europe":
            # European products (EEA)
            if res != "10":
                logger.warning(f"Only 10m resolution available for Europe, got {res}m")
                res = "10"
            if fmt == "insp":
                return "cop-dem-eea-10-insp"
            return "cop-dem-eea-10-dged"
        # Global products (GLO)
        if res == "10":
            logger.warning("10m resolution not available globally, switching to 30m")
            res = "30"

        # Handle reprocessed versions
        suffix = "-r" if reprocessed and res == "30" else ""

        if res == "30":
            if fmt == "dted":
                return f"cop-dem-glo-30-dted{suffix}"
            return f"cop-dem-glo-30-dged{suffix}"
        if res == "90":
            if fmt == "dted":
                return "cop-dem-glo-90-dted"
            return "cop-dem-glo-90-dged"
        # Default fallback
        return "cop-dem-glo-30-dged"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported COP-DEM product types."""
        return [
            "DEM",
            "DTM",
            "ELEVATION",
            "COPERNICUS_DEM",
            "COP_DEM",
            "EEA_10_DGED",
            "EEA_10_INSP",
            "GLO_30_DGED",
            "GLO_30_DTED",
            "GLO_90_DGED",
            "GLO_90_DTED",
            "GLO_30_DGED_R",  # Reprocessed
            "GLO_30_DTED_R",  # Reprocessed
            "DIGITAL_ELEVATION_MODEL",
            "DIGITAL_TERRAIN_MODEL",
            "TERRAIN_MODEL",
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported COP-DEM processing levels."""
        return [
            "LEVEL3",  # Analysis Ready Data
            "L3",
            "ARD",
            "PROCESSED",
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get COP-DEM platform names."""
        return [
            "TANDEM-X",
            "TERRASAR-X",
            "SRTM",
            "COPERNICUS-DEM",
            "WORLDDEM",
            "MULTIMISSION",  # Multi-mission derived products
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get COP-DEM instrument names."""
        return [
            "SAR",  # Synthetic Aperture Radar
            "SRTM",  # Shuttle Radar Topography Mission
            "X-SAR",  # TerraSAR-X/TanDEM-X SAR
            "INTERFEROMETRIC_SAR",
            "RADAR_ALTIMETER",
            "MULTISENSOR",  # Multi-sensor fusion
        ]

    @property
    def supported_resolutions(self) -> list[str]:
        """Get supported DEM resolutions."""
        return ["10m", "30m", "90m"]

    @property
    def supported_coverage_areas(self) -> list[str]:
        """Get supported coverage areas."""
        return ["europe", "global"]

    @property
    def supported_formats(self) -> list[str]:
        """Get supported DEM formats."""
        return ["dged", "dted", "insp"]

    def validate_resolution(self, resolution: str) -> bool:
        """Validate if resolution is supported.

        Args:
            resolution: Resolution to validate (e.g., '10m', '30m', '90m')

        Returns:
            True if resolution is supported
        """
        normalized = resolution.lower().replace("m", "") + "m"
        return normalized in self.supported_resolutions

    def validate_coverage(self, coverage: str) -> bool:
        """Validate if coverage area is supported.

        Args:
            coverage: Coverage area to validate ('europe', 'global')

        Returns:
            True if coverage is supported
        """
        return coverage.lower() in self.supported_coverage_areas

    def validate_format(self, format_type: str) -> bool:
        """Validate if format is supported.

        Args:
            format_type: Format to validate ('dged', 'dted', 'insp')

        Returns:
            True if format is supported
        """
        return format_type.lower() in self.supported_formats

    def validate_grid_id(self, grid_id: str) -> bool:
        """Validate COP-DEM grid ID format.

        Args:
            grid_id: Grid identifier (e.g., 'N60E010', 'S10W020')

        Returns:
            True if grid ID format is valid
        """
        # COP-DEM grid IDs follow format: [N|S]YY[E|W]XXX
        # where YY is latitude (00-90) and XXX is longitude (000-180)
        pattern = r"^[NS]\d{2}[EW]\d{3}$"
        if not re.match(pattern, grid_id):
            return False

        # Extract and validate coordinate values
        lat_part = grid_id[1:3]
        lon_part = grid_id[4:7]

        try:
            lat_val = int(lat_part)
            lon_val = int(lon_part)
            return 0 <= lat_val <= 90 and 0 <= lon_val <= 180
        except ValueError:
            return False

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        grid_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> STACSearchQuery:
        """Add COP-DEM-specific filters to STAC query.

        Args:
            query: Base STAC search query
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter (not applicable for DEM)
            resolution: DEM resolution filter
            coverage: Coverage area filter
            format_type: Format type filter
            grid_ids: Grid ID filters for tile-based access
            **kwargs: Additional DEM-specific filters

        Returns:
            Updated STAC query
        """
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        # Add product type filter
        if product_types:
            if len(product_types) == 1:
                query.query["product_type"] = {"eq": product_types[0]}
            else:
                query.query["product_type"] = {"eq": product_types[0]}

        # Add processing level filter
        if processing_levels:
            if len(processing_levels) == 1:
                query.query["processing:level"] = {"eq": processing_levels[0]}
            else:
                query.query["processing:level"] = {"eq": processing_levels[0]}

        # Add platform filter
        if platforms:
            if len(platforms) == 1:
                query.query["platform"] = {"eq": platforms[0]}
            else:
                query.query["platform"] = {"eq": platforms[0]}

        # Add instrument filter
        if instruments:
            if len(instruments) == 1:
                query.query["instruments"] = {"eq": instruments[0]}
            else:
                query.query["instruments"] = {"eq": instruments[0]}

        # Add DEM-specific filters
        if resolution:
            query.query["dem:resolution"] = {"eq": resolution}

        if coverage:
            query.query["dem:coverage"] = {"eq": coverage}

        if format_type:
            query.query["dem:format"] = {"eq": format_type}

        # Add grid ID filter for tile-based access
        if grid_ids:
            # Validate grid IDs
            valid_grids = [gid for gid in grid_ids if self.validate_grid_id(gid)]
            if valid_grids:
                if len(valid_grids) == 1:
                    query.query["dem:grid_id"] = {"eq": valid_grids[0]}
                else:
                    query.query["dem:grid_id"] = {"in": valid_grids}

        # Add other DEM-specific properties
        for key, value in kwargs.items():
            if key.startswith("dem:") and value is not None:
                query.query[key] = {"eq": value}

        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        grid_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Build COP-DEM-specific OData filter conditions.

        Args:
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter (not applicable for DEM)
            resolution: DEM resolution filter
            coverage: Coverage area filter
            format_type: Format type filter
            grid_ids: Grid ID filters for tile-based access
            **kwargs: Additional DEM-specific filters

        Returns:
            List of OData filter conditions
        """
        filters = []

        if product_types:
            type_conditions = [f"ProductType eq '{pt}'" for pt in product_types]
            filters.append(f"({' or '.join(type_conditions)})")

        if processing_levels:
            level_conditions = [
                f"ProcessingLevel eq '{pl}'" for pl in processing_levels
            ]
            filters.append(f"({' or '.join(level_conditions)})")

        if platforms:
            platform_conditions = [f"PlatformName eq '{p}'" for p in platforms]
            filters.append(f"({' or '.join(platform_conditions)})")

        if instruments:
            instrument_conditions = [f"InstrumentName eq '{i}'" for i in instruments]
            filters.append(f"({' or '.join(instrument_conditions)})")

        # Add DEM-specific filters
        if resolution:
            filters.append(
                f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'resolution' and att/Value eq '{resolution}')"
            )

        if coverage:
            filters.append(
                f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'coverage' and att/Value eq '{coverage}')"
            )

        if format_type:
            filters.append(
                f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'format' and att/Value eq '{format_type}')"
            )

        # Add grid ID filter for tile-based access
        if grid_ids:
            # Validate grid IDs
            valid_grids = [gid for gid in grid_ids if self.validate_grid_id(gid)]
            if valid_grids:
                grid_conditions = [
                    f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'grid_id' and att/Value eq '{gid}')"
                    for gid in valid_grids
                ]
                filters.append(f"({' or '.join(grid_conditions)})")

        return filters

    def search_by_grid_ids(
        self,
        grid_ids: list[str],
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        **kwargs: Any,
    ):
        """Search for DEM tiles by grid IDs.

        Args:
            grid_ids: List of grid identifiers (e.g., ['N60E010', 'N60E011'])
            resolution: DEM resolution filter
            coverage: Coverage area filter
            format_type: Format type filter
            **kwargs: Additional search parameters

        Returns:
            List of matching DEM products

        Raises:
            ValueError: If invalid grid IDs are provided
        """
        # Validate grid IDs
        invalid_grids = [gid for gid in grid_ids if not self.validate_grid_id(gid)]
        if invalid_grids:
            raise ValueError(f"Invalid grid IDs: {invalid_grids}")

        logger.debug(f"Searching COP-DEM tiles for grid IDs: {grid_ids}")

        return self.search_products_sync(
            grid_ids=grid_ids,
            resolution=resolution,
            coverage=coverage,
            format_type=format_type,
            **kwargs,
        )

    def search_by_coordinates(
        self,
        latitude: float,
        longitude: float,
        resolution: str | None = None,
        coverage: str | None = None,
        format_type: str | None = None,
        **kwargs: Any,
    ):
        """Search for DEM tile covering specific coordinates.

        Args:
            latitude: Latitude in decimal degrees (-90 to 90)
            longitude: Longitude in decimal degrees (-180 to 180)
            resolution: DEM resolution filter
            coverage: Coverage area filter
            format_type: Format type filter
            **kwargs: Additional search parameters

        Returns:
            List of matching DEM products

        Raises:
            ValueError: If coordinates are invalid
        """
        if not (-90 <= latitude <= 90):
            raise ValueError(f"Invalid latitude: {latitude} (must be -90 to 90)")
        if not (-180 <= longitude <= 180):
            raise ValueError(f"Invalid longitude: {longitude} (must be -180 to 180)")

        # Convert coordinates to grid ID
        grid_id = self._coordinates_to_grid_id(latitude, longitude)
        logger.debug(
            f"Converted coordinates ({latitude}, {longitude}) to grid ID: {grid_id}"
        )

        return self.search_by_grid_ids(
            grid_ids=[grid_id],
            resolution=resolution,
            coverage=coverage,
            format_type=format_type,
            **kwargs,
        )

    def _coordinates_to_grid_id(self, latitude: float, longitude: float) -> str:
        """Convert decimal coordinates to COP-DEM grid ID.

        Args:
            latitude: Latitude in decimal degrees
            longitude: Longitude in decimal degrees

        Returns:
            Grid ID string (e.g., 'N60E010')
        """
        # Determine hemispheres
        lat_hem = "N" if latitude >= 0 else "S"
        lon_hem = "E" if longitude >= 0 else "W"

        # Convert to grid coordinates
        # COP-DEM uses 1-degree tiles
        lat_tile = int(abs(latitude))
        lon_tile = int(abs(longitude))

        # Format as grid ID
        return f"{lat_hem}{lat_tile:02d}{lon_hem}{lon_tile:03d}"

    def get_available_resolutions_for_area(self, coverage: str) -> list[str]:
        """Get available resolutions for a coverage area.

        Args:
            coverage: Coverage area ('europe', 'global')

        Returns:
            List of available resolutions
        """
        if coverage.lower() == "europe":
            return ["10m"]
        return ["30m", "90m"]

    def get_available_formats_for_resolution(
        self, resolution: str, coverage: str = "global"
    ) -> list[str]:
        """Get available formats for resolution and coverage.

        Args:
            resolution: DEM resolution
            coverage: Coverage area

        Returns:
            List of available formats
        """
        if coverage.lower() == "europe" and resolution == "10m":
            return ["dged", "insp"]
        return ["dged", "dted"]
