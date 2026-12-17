"""Core functionality for AlphaEarth dataset access."""

import ee
import mgrs
from math import cos
from pathlib import Path
from loguru import logger
import geopandas as gpd
from datetime import datetime
from .utils import load_credentials


def epsg_to_utm_zone(epsg_code: str) -> str:
    """Convert EPSG code to UTM zone format with zero-padding.

    Args:
        epsg_code: EPSG code string (e.g., "EPSG:32633", "32633")

    Returns:
        UTM zone string (e.g., "33N", "01S") or original code if not UTM
    """
    # Remove EPSG: prefix if present
    code = epsg_code.replace("EPSG:", "")

    try:
        code_num = int(code)

        # Northern hemisphere: 32601-32660
        if 32601 <= code_num <= 32660:
            zone_num = code_num - 32600
            return f"{zone_num:02d}N"

        # Southern hemisphere: 32701-32760
        elif 32701 <= code_num <= 32760:
            zone_num = code_num - 32700
            return f"{zone_num:02d}S"

    except ValueError:
        pass

    # Return original if not a UTM EPSG code
    return epsg_code


def bounds_to_s2_tiles(bounds: dict, utm_zone: str) -> list[str]:
    """Convert geographic bounds to candidate Sentinel-2 tiles.

    Args:
        bounds: Bounds dict with coordinates array
        utm_zone: UTM zone string (e.g., "33N")

    Returns:
        List of candidate S2 tile identifiers in format like "32UMG"
    """
    if not bounds or "coordinates" not in bounds:
        return []

    # Extract corner coordinates from bounds polygon
    coords = bounds["coordinates"][0]  # First ring of polygon
    if len(coords) < 4:
        return []

    lons = [c[0] for c in coords[:-1]]  # Exclude duplicate last point
    lats = [c[1] for c in coords[:-1]]

    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    # Sample points within the bounds to find potential tiles
    m = mgrs.MGRS()
    tiles = set()

    # Sample several points across the bounds
    lat_samples = [min_lat, (min_lat + max_lat) / 2, max_lat]
    lon_samples = [min_lon, (min_lon + max_lon) / 2, max_lon]

    zone_num = utm_zone.replace("N", "").replace("S", "")  # Extract zone number

    for lat in lat_samples:
        for lon in lon_samples:
            try:
                # Convert to MGRS coordinate (precision 0 gives 100km square)
                mgrs_coord = m.toMGRS(lat, lon, MGRSPrecision=0)
                # Extract zone + 3 MGRS letters (e.g., "32UMG" from "32UMG1234567890")
                if mgrs_coord.startswith(zone_num) and len(mgrs_coord) >= 5:
                    tile_id = mgrs_coord[:5]  # Zone (2 digits) + 3 letters
                    tiles.add(tile_id)
            except Exception:
                continue

    return list(tiles)


def calculate_tile_overlap(image_bounds: dict, s2_tile: str) -> float:
    """Calculate overlap percentage between image bounds and S2 tile.

    Args:
        image_bounds: Image bounds dict with coordinates
        s2_tile: S2 tile identifier (e.g., "32UMG")

    Returns:
        Overlap percentage (0.0 to 1.0)
    """
    try:
        # Get tile boundaries using MGRS
        m = mgrs.MGRS()

        # For 100km MGRS tile, we need to sample corners to get approximate bounds
        # This is a simplified approach - proper implementation would use exact MGRS grid

        # For now, use simplified overlap calculation
        # Extract image bounds
        if not image_bounds or "coordinates" not in image_bounds:
            return 0.0

        coords = image_bounds["coordinates"][0]
        if len(coords) < 4:
            return 0.0

        lons = [c[0] for c in coords[:-1]]
        lats = [c[1] for c in coords[:-1]]

        image_area = (max(lons) - min(lons)) * (max(lats) - min(lats))

        # For simplicity, if we found the tile, assume reasonable overlap
        # A full implementation would calculate exact geometric intersection
        return 0.8  # Placeholder indicating good overlap

    except Exception:
        return 0.0


def get_best_s2_tile(bounds: dict, utm_zone: str) -> str | None:
    """Get the best Sentinel-2 tile for given bounds.

    Args:
        bounds: Image bounds dict
        utm_zone: UTM zone string

    Returns:
        Best S2 tile identifier or None if not found
    """
    tiles = bounds_to_s2_tiles(bounds, utm_zone)

    if not tiles:
        return None

    # If only one tile, return it
    if len(tiles) == 1:
        return tiles[0]

    # Find tile with best overlap
    best_tile = None
    best_overlap = 0.0

    for tile in tiles:
        overlap = calculate_tile_overlap(bounds, tile)
        if overlap > best_overlap:
            best_overlap = overlap
            best_tile = tile

    return best_tile


def generate_short_name(crs: str, bounds: dict, use_s2_grids: bool = True) -> str:
    """Generate unified short name for image block.

    Args:
        crs: CRS/projection string (e.g., "EPSG:32633")
        bounds: Image bounds dict
        use_s2_grids: Whether to use S2 grids when applicable

    Returns:
        Short name string (e.g., "33NMJ" or "33N561")
    """
    # Convert EPSG to UTM zone
    utm_zone = epsg_to_utm_zone(crs)

    # If not a UTM zone, return as-is
    if utm_zone == crs:
        return crs

    # Extract bounds coordinates
    if not bounds or "coordinates" not in bounds:
        return utm_zone + "000"

    coords = bounds["coordinates"][0]  # First ring of polygon
    if len(coords) < 4:
        return utm_zone + "000"

    lons = [c[0] for c in coords[:-1]]  # Exclude duplicate last point
    lats = [c[1] for c in coords[:-1]]

    min_lat, max_lat = min(lats), max(lats)
    extent = max_lat - min_lat

    # Estimate extent in km (rough approximation)
    # At equator: 1 degree ≈ 111km, varies with latitude
    avg_lat = (min_lat + max_lat) / 2
    extent_km = extent * 111 * abs(cos(avg_lat * 3.14159 / 180))

    # Try S2 grids if enabled and extent is substantial (≥50km)
    # S2 tiles are ~110km, so use S2 when image is significant portion of tile
    if use_s2_grids and extent_km >= 50.0:
        s2_tile = get_best_s2_tile(bounds, utm_zone)
        if s2_tile:
            return s2_tile

    # Fallback to numerical method using absolute latitude
    abs_min_lat = abs(min_lat)  # Use absolute value for Southern Hemisphere

    # Determine precision based on extent
    if extent >= 10.0:
        # 2 digits, 1x scaling
        scaling = 1
        digits = 2
    elif extent >= 1.0:
        # 3 digits, 10x scaling
        scaling = 10
        digits = 3
    elif extent >= 0.1:
        # 4 digits, 100x scaling
        scaling = 100
        digits = 4
    else:
        # 5 digits, 1000x scaling
        scaling = 1000
        digits = 5

    # Generate numerical identifier using absolute latitude
    bound_id = int(abs_min_lat * scaling)
    return f"{utm_zone}{bound_id:0{digits}d}"


class AlphaEarthClient:
    """Client for accessing Google's AlphaEarth Satellite Embedding V1 dataset."""

    COLLECTION_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"

    def __init__(self, project_id: str | None = None):
        """Initialize the AlphaEarth client.

        Args:
            project_id: Google Cloud project ID for Earth Engine
        """
        # Load credentials from .env if not provided
        if project_id is None:
            credentials = load_credentials()
            project_id = credentials.get("project_id")

        self.project_id = project_id
        self._authenticated = False
        self._collection = None

    def authenticate(self) -> None:
        """Authenticate with Google Earth Engine using stored credentials."""
        try:
            credentials = load_credentials()

            # Try service account authentication first
            if credentials.get("service_account_email") and credentials.get(
                "private_key_file"
            ):
                private_key_file = credentials["private_key_file"]
                if private_key_file:
                    key_file = Path(private_key_file)
                    if key_file.exists():
                        credentials_obj = ee.ServiceAccountCredentials(
                            credentials["service_account_email"], str(key_file)
                        )
                        ee.Initialize(
                            credentials=credentials_obj, project=self.project_id
                        )
                        logger.info("Authenticated with service account")
                    else:
                        logger.warning(f"Private key file not found: {key_file}")
                        # Fall back to regular authentication
                        self._authenticate_regular()
                else:
                    # Fall back to regular authentication
                    self._authenticate_regular()
            else:
                # Regular OAuth authentication
                self._authenticate_regular()

            self._authenticated = True
            self._collection = ee.ImageCollection(self.COLLECTION_ID)
            logger.info("Successfully authenticated with Google Earth Engine")
        except Exception as e:
            logger.error(f"Failed to authenticate with Earth Engine: {e}")
            raise

    def _authenticate_regular(self) -> None:
        """Regular OAuth authentication."""
        if self.project_id:
            ee.Initialize(project=self.project_id)
        else:
            ee.Initialize()

    def filter_by_geometry(
        self, geometry: gpd.GeoDataFrame | dict | list
    ) -> "AlphaEarthQuery":
        """Filter dataset by geographic area.

        Args:
            geometry: GeoDataFrame, GeoJSON dict, or coordinate list

        Returns:
            AlphaEarthQuery object for method chaining
        """
        if not self._authenticated:
            raise RuntimeError("Must authenticate before querying")

        return AlphaEarthQuery(self._collection).filter_by_geometry(geometry)

    def filter_by_time(
        self, start_date: str | datetime, end_date: str | datetime
    ) -> "AlphaEarthQuery":
        """Filter dataset by time period.

        Args:
            start_date: Start date (YYYY-MM-DD format or datetime)
            end_date: End date (YYYY-MM-DD format or datetime)

        Returns:
            AlphaEarthQuery object for method chaining
        """
        if not self._authenticated:
            raise RuntimeError("Must authenticate before querying")

        return AlphaEarthQuery(self._collection).filter_by_time(start_date, end_date)


class AlphaEarthQuery:
    """Query builder for AlphaEarth dataset."""

    def __init__(self, collection: ee.ImageCollection):
        """Initialize query with Earth Engine collection."""
        self.collection = collection
        self._filters: list[str] = []

    def filter_by_geometry(
        self, geometry: gpd.GeoDataFrame | dict | list
    ) -> "AlphaEarthQuery":
        """Filter by geographic area."""
        ee_geometry = self._convert_to_ee_geometry(geometry)
        self.collection = self.collection.filterBounds(ee_geometry)
        self._filters.append("geometry_filter")
        logger.info("Applied geometry filter")
        return self

    def filter_by_time(
        self, start_date: str | datetime, end_date: str | datetime
    ) -> "AlphaEarthQuery":
        """Filter by time period."""
        if isinstance(start_date, datetime):
            start_date = start_date.strftime("%Y-%m-%d")
        if isinstance(end_date, datetime):
            end_date = end_date.strftime("%Y-%m-%d")

        self.collection = self.collection.filterDate(start_date, end_date)
        self._filters.append(f"time_filter_{start_date}_to_{end_date}")
        logger.info(f"Applied time filter: {start_date} to {end_date}")
        return self

    def _convert_to_ee_geometry(
        self, geometry: gpd.GeoDataFrame | dict | list
    ) -> ee.Geometry:
        """Convert various geometry formats to Earth Engine geometry."""
        if isinstance(geometry, gpd.GeoDataFrame):
            # Convert GeoDataFrame to GeoJSON and take first geometry
            geojson = geometry.geometry.iloc[0].__geo_interface__
            return ee.Geometry(geojson)
        elif isinstance(geometry, dict):
            # Assume GeoJSON format
            return ee.Geometry(geometry)
        elif isinstance(geometry, list) and len(geometry) == 2:
            # Assume [lon, lat] point
            return ee.Geometry.Point(geometry)
        else:
            raise ValueError("Unsupported geometry format")

    def get_detailed_metadata(self, image_id: str) -> dict:
        """Get comprehensive metadata for a specific image.

        Args:
            image_id: The Earth Engine image ID

        Returns:
            Dictionary containing detailed metadata including spatial info
        """
        image = ee.Image(image_id)

        # Get basic image info
        image_info = image.getInfo()

        # Extract spatial metadata
        metadata = {
            "id": image_id,
            "bands": image_info.get("bands", []),
            "properties": image_info.get("properties", {}),
        }

        # Get projection and spatial info from first band if available
        bands = metadata["bands"]
        if bands:
            first_band = bands[0]
            band_name = first_band.get("id", "")

            try:
                # Get projection info
                projection = image.select(band_name).projection()
                proj_info = projection.getInfo()

                metadata["spatial"] = {
                    "projection": {
                        "crs": proj_info.get("crs"),
                        "transform": proj_info.get("transform"),
                    },
                    "scale": projection.nominalScale().getInfo(),
                }

                # Get image geometry bounds with error margin
                geometry = image.geometry()
                bounds = geometry.bounds(maxError=1).getInfo()  # 1 meter error margin
                metadata["spatial"]["bounds"] = bounds

            except Exception as e:
                logger.warning(f"Could not retrieve spatial metadata: {e}")
                metadata["spatial"] = {"error": str(e)}

        return metadata

    def format_verbose_metadata(self, metadata: dict, use_s2_grids: bool = True) -> str:
        """Format detailed metadata for display.

        Args:
            metadata: Metadata dictionary from get_detailed_metadata()
            use_s2_grids: Whether to use S2 grid naming when applicable

        Returns:
            Formatted string for display
        """
        lines = []

        # Spatial information
        spatial = metadata.get("spatial", {})
        if "error" in spatial:
            lines.append(f"    Spatial Info: Error - {spatial['error']}")
        else:
            # Projection info
            proj = spatial.get("projection", {})
            crs = proj.get("crs", "Unknown")
            transform = proj.get("transform", [])
            scale = spatial.get("scale", "Unknown")

            # Convert CRS to UTM zone format
            utm_zone = epsg_to_utm_zone(crs)
            lines.append(f"    Projection: {utm_zone}")
            lines.append(f"    CRS: {crs}")

            # Generate block ID using bounds and grid preference
            bounds = spatial.get("bounds")
            if bounds:
                block_id = generate_short_name(crs, bounds, use_s2_grids)
                lines.append(f"    Block ID: {block_id}")

            lines.append(f"    Scale: {scale}m")

            if transform:
                lines.append(f"    Transform: [{', '.join(map(str, transform))}]")

            # Bounds info
            if bounds and "coordinates" in bounds:
                coords = bounds["coordinates"][0]  # First ring of polygon
                if len(coords) >= 4:  # Should have at least 4 points
                    lons = [c[0] for c in coords[:-1]]  # Exclude duplicate last point
                    lats = [c[1] for c in coords[:-1]]
                    lines.append(
                        f"    Bounds: {min(lons):.6f}, {min(lats):.6f} to {max(lons):.6f}, {max(lats):.6f}"
                    )

        # Band information
        bands = metadata.get("bands", [])
        if bands:
            lines.append(f"    Bands: {len(bands)}")

        # Key properties
        properties = metadata.get("properties", {})
        if properties:
            interesting_props = [
                "system:version",
                "system:asset_size",
                "system:footprint",
            ]
            for prop in interesting_props:
                if prop in properties:
                    lines.append(f"    {prop}: {properties[prop]}")

        return "\n".join(lines)

    def download(
        self,
        output_path: Path,
        filename_prefix: str = "alphaearth",
        use_s2_grids: bool = True,
        dry_run: bool = False,
    ) -> list[Path]:
        """Download filtered data as GeoTIFF files.

        Args:
            output_path: Directory to save files
            filename_prefix: Prefix for output filenames
            use_s2_grids: Whether to use S2 grids when applicable for filename generation
            dry_run: If True, simulate download without enqueueing to Google Drive

        Returns:
            List of downloaded file paths
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # Get collection info
        collection_info = self.collection.getInfo()
        image_count = len(collection_info.get("features", []))

        if image_count == 0:
            if dry_run:
                logger.warning("DRY-RUN: No images found matching the query filters")
            else:
                logger.warning("No images found matching the query filters")
            return []

        if dry_run:
            logger.info(f"DRY-RUN: Found {image_count} images to download")
        else:
            logger.info(f"Found {image_count} images to download")

        downloaded_files = []

        # Process each image individually
        for i, feature in enumerate(collection_info["features"]):
            image_id = feature["id"]
            image = ee.Image(image_id)

            # Extract date from image properties
            date_info = feature.get("properties", {}).get("system:time_start")
            if date_info:
                date_str = datetime.fromtimestamp(date_info / 1000).strftime("%Y%m%d")
            else:
                date_str = f"img_{i:03d}"

            # Generate tiling-based prefix using spatial metadata
            tiling_prefix = None
            try:
                metadata = self.get_detailed_metadata(image_id)
                spatial = metadata.get("spatial", {})

                if (
                    "error" not in spatial
                    and "projection" in spatial
                    and "bounds" in spatial
                ):
                    crs = spatial["projection"].get("crs")
                    bounds = spatial.get("bounds")

                    if crs and bounds:
                        tiling_prefix = generate_short_name(crs, bounds, use_s2_grids)

            except Exception as e:
                logger.warning(f"Could not generate tiling prefix for {image_id}: {e}")

            # Build filename with tiling prefix
            if tiling_prefix:
                filename = f"{filename_prefix}_{tiling_prefix}_{date_str}.tif"
                description = f"alphaearth_export_{tiling_prefix}_{date_str}"
                drive_prefix = f"{filename_prefix}_{tiling_prefix}_{date_str}"
            else:
                # Fallback to original naming
                filename = f"{filename_prefix}_{date_str}.tif"
                description = f"alphaearth_export_{date_str}"
                drive_prefix = f"{filename_prefix}_{date_str}"

            file_path = output_path / filename

            try:
                if dry_run:
                    logger.info(f"DRY-RUN: Would export {filename} (task not started)")
                else:
                    # Export to Google Drive (requires manual download)
                    # Note: Direct download to local filesystem requires additional setup
                    logger.info(f"Initiating export for {filename}")
                    task = ee.batch.Export.image.toDrive(
                        image=image,
                        description=description,
                        folder="alphaearth_exports",
                        fileNamePrefix=drive_prefix,
                        scale=10,  # 10m resolution
                        maxPixels=1e9,
                    )
                    task.start()
                    logger.info(f"Export task started for {filename}")

                downloaded_files.append(file_path)

            except Exception as e:
                if dry_run:
                    logger.error(f"DRY-RUN: Would fail to export {filename}: {e}")
                else:
                    logger.error(f"Failed to export {filename}: {e}")

        if dry_run:
            logger.info(
                f"DRY-RUN: {len(downloaded_files)} files would be downloaded (no tasks enqueued to Google Drive)"
            )

        return downloaded_files
