"""Vector I/O for the post-processing pipeline.

GeoPackage writes are staged on a local disk before being copied (SQLite cannot
lock on CIFS), and every GeoParquet write has the ``geoarrow.*`` Arrow extension
type stripped so GDAL <= 3.12 does not lose the CRS.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from loguru import logger

_EXT_KEYS = (b"ARROW:extension:name", b"ARROW:extension:metadata")
_STAGE_CANDIDATES = (os.environ.get("NATURKART_STAGE_DIR"),)


def stage_dir() -> str | None:
    """A writable directory on a big local disk (NATURKART_STAGE_DIR), or None to fall back to /tmp."""
    for candidate in _STAGE_CANDIDATES:
        if not candidate:
            continue
        p = Path(candidate)
        try:
            p.mkdir(parents=True, exist_ok=True)
            if os.access(p, os.W_OK):
                return str(p)
        except OSError:
            continue
    return None


def strip_geoarrow_extension_type(path: Path) -> bool:
    """Drop geoarrow.* extension metadata so GDAL <= 3.12 keeps the CRS on read."""
    table = pq.read_table(path)
    new_fields, changed = [], False
    for field in table.schema:
        md = field.metadata or {}
        if md.get(b"ARROW:extension:name", b"").startswith(b"geoarrow"):
            new_md = {k: v for k, v in md.items() if k not in _EXT_KEYS}
            new_fields.append(
                pa.field(
                    field.name,
                    field.type,
                    nullable=field.nullable,
                    metadata=new_md or None,
                )
            )
            changed = True
        else:
            new_fields.append(field)
    if not changed:
        return False
    new_schema = pa.schema(new_fields, metadata=table.schema.metadata)
    pq.write_table(
        pa.Table.from_arrays(table.columns, schema=new_schema),
        path,
        compression="zstd",
    )
    return True


def write_parquet(gdf: gpd.GeoDataFrame, path: Path) -> None:
    """Write GeoParquet locally (no staging needed) with the CRS hot-fix applied."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, index=False, compression="zstd")
    strip_geoarrow_extension_type(path)


def write_vector(gdf: gpd.GeoDataFrame, path: Path, layer: str = "polygons") -> None:
    """Write by extension: .parquet direct, .gpkg staged locally first.

    GeoPackage is SQLite-backed and cannot be written to a CIFS mount, so it is
    built on a local disk and copied with ``shutil.copyfile`` (``copy``/``copy2``
    would fail on the destination's chmod/utime).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        write_parquet(gdf, path)
    elif suffix == ".gpkg":
        with tempfile.TemporaryDirectory(prefix="naturkart_gpkg_", dir=stage_dir()) as tmp:
            local = Path(tmp) / path.name
            gdf.to_file(local, layer=layer, driver="GPKG")
            if path.exists():
                path.unlink()
            shutil.copyfile(local, path)
    else:
        raise ValueError(f"unsupported vector extension: {path.suffix}")

    size_mb = path.stat().st_size / 1e6
    logger.info(f"wrote {path}: {len(gdf):,} features, {size_mb:.1f} MB")


_LAYER_STYLES_SQL = """CREATE TABLE IF NOT EXISTS layer_styles (
    id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT(256),
    f_table_schema TEXT(256), f_table_name TEXT(256), f_geometry_column TEXT(256),
    styleName TEXT(30), styleQML TEXT, styleSLD TEXT, useAsDefault BOOLEAN,
    description TEXT, owner TEXT(30), ui TEXT(30),
    update_time DATETIME DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))"""


def _insert_styles(local: Path, styles: dict[str, str]) -> None:
    """QGIS default styles (``layer_styles`` table) into a local GeoPackage;
    a layer's earlier style of the same name is replaced."""
    with sqlite3.connect(local) as con:
        con.execute(_LAYER_STYLES_SQL)
        con.execute(
            "INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier) "
            "VALUES ('layer_styles', 'attributes', 'layer_styles')"
        )
        geom = dict(con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns"))
        for layer, qml in styles.items():
            if layer not in geom:
                raise ValueError(f"{local.name} has no layer {layer!r}")
            con.execute(
                "DELETE FROM layer_styles WHERE f_table_name = ? AND styleName = ?",
                (layer, layer),
            )
            con.execute(
                "INSERT INTO layer_styles (f_table_catalog, f_table_schema, "
                "f_table_name, f_geometry_column, styleName, styleQML, styleSLD, "
                "useAsDefault, description) VALUES ('', '', ?, ?, ?, ?, '', 1, ?)",
                (layer, geom[layer], layer, qml, "naturkart postprocess"),
            )


def write_gpkg_layers(
    layers: dict[str, gpd.GeoDataFrame] | Iterable[tuple[str, gpd.GeoDataFrame]],
    path: Path,
    styles: dict[str, str] | None = None,
) -> None:
    """Several layers into one GeoPackage, staged locally (see write_vector),
    with optional QGIS default styles (layer name -> .qml text). ``layers``
    may be a lazy iterable of (name, frame) pairs, so only one layer is in
    memory at a time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = layers.items() if isinstance(layers, dict) else layers
    n_rows = {}
    with tempfile.TemporaryDirectory(prefix="naturkart_gpkg_", dir=stage_dir()) as tmp:
        local = Path(tmp) / path.name
        for name, gdf in items:
            gdf.to_file(local, layer=name, driver="GPKG")
            n_rows[name] = len(gdf)
            del gdf
        if styles:
            _insert_styles(local, styles)
        if path.exists():
            path.unlink()
        shutil.copyfile(local, path)
    counts = ", ".join(f"{k} {n:,}" for k, n in n_rows.items())
    logger.info(f"wrote {path}: {counts}; {path.stat().st_size / 1e6:.1f} MB")


def read_tiles(path: Path, id_column: str | None = None, aoi=None, crs=None) -> gpd.GeoDataFrame:
    """Read a tiling layer, optionally keeping only tiles that meet an AOI.

    Returns a frame with a ``tile_id`` column (from ``id_column`` or the row index).
    """
    bbox = shapely.bounds(aoi) if aoi is not None else None
    tiles = gpd.read_file(path, bbox=tuple(bbox) if bbox is not None else None)
    if crs is not None and tiles.crs is not None and tiles.crs != crs:
        tiles = tiles.to_crs(crs)
    tiles = tiles.reset_index(drop=True)
    tiles["tile_id"] = (
        tiles[id_column].astype(str) if id_column and id_column in tiles.columns else tiles.index.astype(str)
    )
    if aoi is not None:
        shapely.prepare(aoi)
        tiles = tiles[shapely.intersects(aoi, tiles.geometry.values)]
    return tiles.reset_index(drop=True)


def read_aoi(path: Path, crs=None):
    """Union of an AOI file as a single prepared geometry."""
    gdf = gpd.read_file(path)
    if crs is not None and gdf.crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    return shapely.union_all(gdf.geometry.values)
