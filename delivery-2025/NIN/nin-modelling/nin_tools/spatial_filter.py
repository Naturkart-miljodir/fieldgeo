"""
Spatial filtering utilities for NiN datasets based on Areas of Interest (AOI).

This module provides functionality to filter NiN datasets based on spatial
intersection with areas of interest, with options to extract data both
within and outside the AOI boundaries.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import yaml

from .file_utils import save_geodataframe_robust


class AOISpatialFilter:
    """
    Filter NiN datasets based on Areas of Interest (AOI).

    This class handles spatial filtering of NiN datasets, allowing extraction
    of data that falls within or outside defined areas of interest.
    """

    def __init__(self, config_dir: Path | None = None):
        """
        Initialize the spatial filter with configuration directory.

        Args:
            config_dir: Path to configuration directory. If None, uses default
                       location relative to the package.
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent / "configs"

        self.config_dir = Path(config_dir)
        self.aoi_config = self._load_aoi_config()

    def _load_aoi_config(self) -> dict[str, dict[str, str]]:
        """Load Areas of Interest configuration."""
        aoi_file = self.config_dir / "datasets" / "aoi" / "areas_of_interest.yaml"

        try:
            with open(aoi_file, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Areas of interest file not found: {aoi_file}"
            ) from None
        except yaml.YAMLError as e:
            raise ValueError(
                f"Invalid YAML in AOI file {aoi_file}: {e}"
            ) from None

    def get_available_aois(self) -> dict[str, dict[str, str]]:
        """
        Get all available Areas of Interest from configuration.

        Returns:
            Dictionary mapping AOI group names to their sub-AOIs and paths
        """
        return self.aoi_config

    def load_aoi_geometry(self, aoi_group: str, aoi_name: str) -> gpd.GeoDataFrame:
        """
        Load AOI geometry from file.

        Args:
            aoi_group: The AOI group name (e.g., 'fjell-project-AOI')
            aoi_name: The specific AOI name within the group

        Returns:
            GeoDataFrame containing the AOI geometry

        Raises:
            ValueError: If AOI not found in configuration
            FileNotFoundError: If AOI file doesn't exist
        """
        if aoi_group not in self.aoi_config:
            available_groups = list(self.aoi_config.keys())
            raise ValueError(
                f"AOI group '{aoi_group}' not found in configuration. "
                f"Available groups: {available_groups}"
            )

        aoi_group_config = self.aoi_config[aoi_group]
        if aoi_name not in aoi_group_config:
            available_aois = list(aoi_group_config.keys())
            raise ValueError(
                f"AOI '{aoi_name}' not found in group '{aoi_group}'. "
                f"Available AOIs: {available_aois}"
            )

        aoi_path = Path(aoi_group_config[aoi_name])
        if not aoi_path.exists():
            raise FileNotFoundError(f"AOI file not found: {aoi_path}")

        try:
            aoi_gdf = gpd.read_file(aoi_path)
            print(f"Loaded AOI '{aoi_name}' from {aoi_path}: {len(aoi_gdf)} geometries")
            return aoi_gdf
        except Exception as e:
            raise ValueError(f"Failed to read AOI file {aoi_path}: {e}") from None

    def filter_by_aoi(
        self,
        nin_data: gpd.GeoDataFrame,
        aoi_group: str,
        aoi_name: str,
        within_aoi_path: str | Path | None = None,
        outside_aoi_path: str | Path | None = None,
        predicate: str = "intersects"
    ) -> tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame | None]:
        """
        Filter NiN data based on spatial relationship with AOI.

        Args:
            nin_data: GeoDataFrame containing NiN data to filter
            aoi_group: The AOI group name
            aoi_name: The specific AOI name within the group
            within_aoi_path: Path to save data within AOI (if None, not saved)
            outside_aoi_path: Path to save data outside AOI (if None, not saved)
            predicate: Spatial predicate for filtering ('intersects', 'within', 'contains')

        Returns:
            Tuple of (within_aoi_data, outside_aoi_data). Either can be None if
            corresponding path is not provided.

        Raises:
            ValueError: If invalid parameters provided
        """
        # Validate inputs
        if predicate not in ["intersects", "within", "contains"]:
            raise ValueError(f"Invalid predicate '{predicate}'. Must be one of: intersects, within, contains")

        if within_aoi_path is None and outside_aoi_path is None:
            raise ValueError("At least one of within_aoi_path or outside_aoi_path must be provided")

        # Load AOI geometry
        aoi_gdf = self.load_aoi_geometry(aoi_group, aoi_name)

        # Ensure both datasets have the same CRS
        if nin_data.crs != aoi_gdf.crs:
            print(f"Converting AOI CRS from {aoi_gdf.crs} to {nin_data.crs}")
            aoi_gdf = aoi_gdf.to_crs(nin_data.crs)

        # Create union of all AOI geometries for filtering
        aoi_union = aoi_gdf.geometry.unary_union

        print(f"Filtering {len(nin_data)} NiN records using '{predicate}' with AOI...")

        # Perform spatial filtering
        if predicate == "intersects":
            within_mask = nin_data.geometry.intersects(aoi_union)
        elif predicate == "within":
            within_mask = nin_data.geometry.within(aoi_union)
        elif predicate == "contains":
            within_mask = nin_data.geometry.apply(lambda geom: aoi_union.contains(geom))

        # Split data
        within_aoi_data = None
        outside_aoi_data = None

        if within_aoi_path is not None:
            within_aoi_data = nin_data[within_mask].copy()
            print(f"Found {len(within_aoi_data)} records within AOI")

        if outside_aoi_path is not None:
            outside_aoi_data = nin_data[~within_mask].copy()
            print(f"Found {len(outside_aoi_data)} records outside AOI")

        # Save data to files if paths provided
        if within_aoi_path is not None and within_aoi_data is not None:
            within_path = Path(within_aoi_path)
            save_geodataframe_robust(within_aoi_data, within_path, driver="GPKG")
            print(f"Saved {len(within_aoi_data)} records within AOI to {within_path}")

        if outside_aoi_path is not None and outside_aoi_data is not None:
            outside_path = Path(outside_aoi_path)
            save_geodataframe_robust(outside_aoi_data, outside_path, driver="GPKG")
            print(f"Saved {len(outside_aoi_data)} records outside AOI to {outside_path}")

        return within_aoi_data, outside_aoi_data

    def filter_multiple_datasets(
        self,
        datasets: dict[str, gpd.GeoDataFrame],
        aoi_group: str,
        aoi_name: str,
        within_base_path: str | Path | None = None,
        outside_base_path: str | Path | None = None,
        predicate: str = "intersects"
    ) -> dict[str, tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame | None]]:
        """
        Filter multiple NiN datasets based on AOI.

        Args:
            datasets: Dictionary mapping dataset names to GeoDataFrames
            aoi_group: The AOI group name
            aoi_name: The specific AOI name within the group
            within_base_path: Base path for saving within-AOI data (dataset names will be appended)
            outside_base_path: Base path for saving outside-AOI data (dataset names will be appended)
            predicate: Spatial predicate for filtering

        Returns:
            Dictionary mapping dataset names to (within_aoi_data, outside_aoi_data) tuples
        """
        results = {}

        for dataset_name, gdf in datasets.items():
            print(f"\nProcessing dataset: {dataset_name}")

            # Generate paths for this dataset
            within_path = None
            outside_path = None

            if within_base_path is not None:
                within_path = Path(within_base_path) / f"{dataset_name}_within_aoi.gpkg"

            if outside_base_path is not None:
                outside_path = Path(outside_base_path) / f"{dataset_name}_outside_aoi.gpkg"

            # Filter the dataset
            within_data, outside_data = self.filter_by_aoi(
                gdf, aoi_group, aoi_name, within_path, outside_path, predicate
            )

            results[dataset_name] = (within_data, outside_data)

        return results

    def get_aoi_summary(self, aoi_group: str, aoi_name: str) -> dict[str, str | int | float | list | None]:
        """
        Get summary information about an AOI.

        Args:
            aoi_group: The AOI group name
            aoi_name: The specific AOI name within the group

        Returns:
            Dictionary containing AOI summary information
        """
        aoi_gdf = self.load_aoi_geometry(aoi_group, aoi_name)

        return {
            "aoi_group": aoi_group,
            "aoi_name": aoi_name,
            "geometry_count": len(aoi_gdf),
            "crs": str(aoi_gdf.crs),
            "bounds": aoi_gdf.total_bounds.tolist(),
            "total_area_m2": aoi_gdf.geometry.area.sum() if not aoi_gdf.crs.is_geographic else None,
            "file_path": self.aoi_config[aoi_group][aoi_name]
        }

