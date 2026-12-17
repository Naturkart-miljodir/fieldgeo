"""Schema-level parquet metadata: facts about the file, not about a row.

Written in the same rewrite that strips the geoarrow extension type, so the
CRS fix and the metadata cannot get out of step.
"""

import json

import geopandas as gpd
import pyarrow.parquet as pq
from shapely.geometry import Point

from naturkart.nin.file_utils import gdal_metadata_entries, save_geodataframe


def _gdf():
    return gpd.GeoDataFrame(
        {"value": [1, 2], "geometry": [Point(0, 0), Point(1, 1)]},
        crs="EPSG:25833",
    )


class TestFileMetadata:
    def test_metadata_round_trips(self, tmp_path):
        path = tmp_path / "out.parquet"
        save_geodataframe(_gdf(), path, file_metadata={"nin_target_type": "lm"})
        metadata = pq.read_schema(path).metadata
        assert metadata[b"nin_target_type"] == b"lm"

    def test_geo_metadata_survives(self, tmp_path):
        """The CRS lives in the schema-level `geo` key — do not clobber it."""
        path = tmp_path / "out.parquet"
        save_geodataframe(_gdf(), path, file_metadata={"nin_target_type": "lm"})
        assert b"geo" in pq.read_schema(path).metadata
        assert gpd.read_parquet(path).crs.to_epsg() == 25833

    def test_no_metadata_is_a_valid_save(self, tmp_path):
        path = tmp_path / "out.parquet"
        save_geodataframe(_gdf(), path)
        assert b"nin_target_type" not in (pq.read_schema(path).metadata or {})

    def test_file_metadata_is_not_forwarded_as_a_parquet_argument(self, tmp_path):
        """It is consumed by the rewrite, not passed through to to_parquet."""
        path = tmp_path / "out.parquet"
        save_geodataframe(_gdf(), path, file_metadata={"k": "v"})
        assert gpd.read_parquet(path).columns.tolist() == ["value", "geometry"]


class TestGdalMetadataEntries:
    """GDAL ignores unknown keys; these are the ones it reads back."""

    def test_layer_metadata_uses_the_default_domain(self):
        entries = gdal_metadata_entries({"nin_target_type": "lm_ordinal"})
        assert json.loads(entries["gdal:metadata"]) == {"": {"nin_target_type": "lm_ordinal"}}

    def test_field_descriptions_are_keyed_by_column(self):
        entries = gdal_metadata_entries(None, {"LM-UF": {"alternative_name": "LM-UF (0=a)", "comment": "0=a"}})
        assert json.loads(entries["gdal:schema"]) == {
            "columns": {"LM-UF": {"alternative_name": "LM-UF (0=a)", "comment": "0=a"}}
        }

    def test_no_column_type_is_written(self):
        """A wrong OGR type would change how the column reads."""
        entries = gdal_metadata_entries(None, {"LM-UF": {"comment": "0=a"}})
        assert "type" not in json.loads(entries["gdal:schema"])["columns"]["LM-UF"]

    def test_empty_inputs_produce_no_entries(self):
        assert gdal_metadata_entries() == {}
        assert gdal_metadata_entries({}, {}) == {}

    def test_entries_survive_a_save(self, tmp_path):
        path = tmp_path / "out.parquet"
        entries = gdal_metadata_entries({"nin_target_type": "lm_ordinal"})
        save_geodataframe(_gdf(), path, file_metadata=entries)
        stored = pq.ParquetFile(path).metadata.metadata
        assert json.loads(stored[b"gdal:metadata"])[""] == {"nin_target_type": "lm_ordinal"}
