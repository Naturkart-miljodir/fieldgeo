"""
File system utilities for handling cross-platform and network filesystem issues.

This module provides utilities to work around common issues when saving files
to different filesystems, particularly network shares (SMB/CIFS) that may not
support certain operations.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import geopandas as gpd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

_EXT_KEYS = (b"ARROW:extension:name", b"ARROW:extension:metadata")


def gdal_metadata_entries(
    layer_metadata: dict[str, str] | None = None,
    field_descriptions: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """Parquet key/value entries GDAL reads back as layer and field metadata.

    GDAL ignores unknown keys, so metadata a human should see has to use its
    own conventions:

    - ``gdal:metadata`` -> ``{"<domain>": {key: value}}``; the empty domain is
      the default one, shown in QGIS under Layer Properties > Information.
    - ``gdal:schema`` -> ``{"columns": {name: {alternative_name, comment}}}``,
      shown in QGIS under Layer Properties > Fields and as attribute-table
      tooltips.

    The column ``type`` GDAL writes here is omitted: a wrong one would change
    how the column reads, and without it GDAL infers the type from Arrow.
    """
    entries: dict[str, str] = {}
    if layer_metadata:
        entries["gdal:metadata"] = json.dumps({"": dict(layer_metadata)}, ensure_ascii=False)
    if field_descriptions:
        entries["gdal:schema"] = json.dumps({"columns": field_descriptions}, ensure_ascii=False)
    return entries


def finalize_parquet_schema(parquet_path: Path, file_metadata: dict[str, str] | None = None) -> bool:
    """Drop geoarrow.* extension types and attach file-level metadata.

    GDAL's Parquet driver (<=3.12.x, bundled with QGIS 4.0) short-circuits on
    the unknown extension type and never falls back to the schema-level `geo`
    metadata, so the layer opens with no CRS. The schema-level metadata is
    preserved, so GeoParquet-aware readers are unaffected.

    `file_metadata` is merged into the same schema-level metadata (facts about
    the file as a whole, e.g. what an ordinal label column's numbers mean).
    Returns True if the file was rewritten.
    """
    table = pq.read_table(parquet_path)
    schema = table.schema
    new_fields = []
    changed = False
    for field in schema:
        md = field.metadata or {}
        if md.get(b"ARROW:extension:name", b"").startswith(b"geoarrow"):
            new_md = {k: v for k, v in md.items() if k not in _EXT_KEYS}
            new_fields.append(
                pa.field(
                    field.name,
                    field.type,
                    nullable=field.nullable,
                    metadata=new_md if new_md else None,
                )
            )
            changed = True
        else:
            new_fields.append(field)

    metadata = dict(schema.metadata or {})
    if file_metadata:
        metadata.update(
            {
                key.encode() if isinstance(key, str) else key: value.encode() if isinstance(value, str) else value
                for key, value in file_metadata.items()
            }
        )
        changed = True

    if not changed:
        return False
    new_schema = pa.schema(new_fields, metadata=metadata)
    new_table = pa.Table.from_arrays(table.columns, schema=new_schema)
    pq.write_table(new_table, parquet_path, compression="zstd")
    return True


def save_geodataframe(
    gdf: gpd.GeoDataFrame,
    output_path: str | Path,
    **kwargs,
) -> None:
    """
    Save a GeoDataFrame, auto-detecting format from file extension.

    Supports .parquet (GeoParquet) and .gpkg (GeoPackage). For network
    filesystems, uses a temp-file-then-copy strategy to avoid SQLite
    locking issues with GeoPackage.

    Args:
        gdf: GeoDataFrame to save
        output_path: Target path (.parquet or .gpkg)
        **kwargs: Additional arguments passed to the save method. `file_metadata`
            (parquet only) is written as schema-level key/value metadata rather
            than passed on.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".parquet":
        _save_parquet(gdf, output_path, **kwargs)
    elif suffix == ".gpkg":
        _save_gpkg(gdf, output_path, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {suffix}. Use .parquet or .gpkg")

    logger.info(f"Saved {len(gdf)} rows to {output_path}")


def load_geodataframe(path: str | Path, **kwargs) -> gpd.GeoDataFrame:
    """
    Load a GeoDataFrame, auto-detecting format from file extension.

    Args:
        path: Path to .parquet or .gpkg file
        **kwargs: Additional arguments passed to the read method

    Returns:
        Loaded GeoDataFrame
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return gpd.read_parquet(path, **kwargs)
    elif suffix in (".gpkg", ".shp", ".geojson"):
        return gpd.read_file(path, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {suffix}")


def _save_parquet(gdf: gpd.GeoDataFrame, output_path: Path, **kwargs) -> None:
    """Save as GeoParquet. Network-safe (no SQLite locking)."""
    # The row index is meaningless after filtering; writing it would leak an
    # __index_level_0__ column into the otherwise uniform schema.
    kwargs.setdefault("index", False)
    file_metadata = kwargs.pop("file_metadata", None)
    if _is_network_path(output_path):
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            gdf.to_parquet(tmp_path, **kwargs)
            finalize_parquet_schema(tmp_path, file_metadata)
            shutil.copyfile(str(tmp_path), str(output_path))
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        gdf.to_parquet(output_path, **kwargs)
        finalize_parquet_schema(output_path, file_metadata)


def _save_gpkg(gdf: gpd.GeoDataFrame, output_path: Path, **kwargs) -> None:
    """Save as GeoPackage with network filesystem workaround."""
    if _is_network_path(output_path):
        with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            gdf.to_file(tmp_path, driver="GPKG", **kwargs)
            shutil.copyfile(str(tmp_path), str(output_path))
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        gdf.to_file(output_path, driver="GPKG", **kwargs)


def _is_network_path(path: Path) -> bool:
    """Detect if a path is likely on a network filesystem."""
    path_str = str(path)
    network_patterns = ["/mnt/", "//", "/net/", "/media/"]
    return any(path_str.startswith(p) for p in network_patterns)
