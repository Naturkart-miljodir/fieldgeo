"""Tests for the uniform harmonized column set (conform_to_output_schema)."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from naturkart.nin.metadata import _load_output_schema, conform_to_output_schema
from naturkart.nin.utils import SURVEY_DATE_DTYPE, parse_survey_dates


def _gdf(**columns):
    n = len(next(iter(columns.values())))
    return gpd.GeoDataFrame(
        {**columns, "geometry": [Point(i, i) for i in range(n)]},
        crs="EPSG:25833",
    )


class TestConformToOutputSchema:
    """Every harmonized dataset exposes the identical column set."""

    def test_all_schema_columns_are_present(self):
        out = conform_to_output_schema(_gdf(nin3_hovedtype=["NA-TA03"]))
        assert set(_load_output_schema()) <= set(out.columns)

    def test_missing_columns_are_null_with_schema_types(self):
        out = conform_to_output_schema(_gdf(nin3_hovedtype=["NA-TA03"]))
        assert pd.isna(out["nin_coverage_pct"].iloc[0])
        assert out["nin_coverage_pct"].dtype == "float64"
        assert pd.isna(out["survey_date"].iloc[0])
        assert out["survey_date"].dtype == SURVEY_DATE_DTYPE
        assert out["nin3_kle"].iloc[0] is None

    def test_date_less_datasets_concat_without_losing_the_dtype(self):
        """A naive NaT column would make the combined column object dtype."""
        dated = conform_to_output_schema(
            _gdf(
                nin3_hovedtype=["NA-TA03"],
                survey_date=parse_survey_dates(pd.Series(["2025-04-11"])),
            )
        )
        undated = conform_to_output_schema(_gdf(nin3_hovedtype=["NA-TA04"]))
        combined = pd.concat([dated, undated], ignore_index=True)
        assert combined["survey_date"].dtype == SURVEY_DATE_DTYPE

    def test_existing_values_are_untouched(self):
        out = conform_to_output_schema(_gdf(nin3_hovedtype=["NA-TA03"], nin_coverage_pct=[80.0]))
        assert out["nin3_hovedtype"].iloc[0] == "NA-TA03"
        assert out["nin_coverage_pct"].iloc[0] == 80.0

    def test_columns_follow_schema_order_with_extras_last(self):
        out = conform_to_output_schema(_gdf(extra_col=["x"], nin3_hovedtype=["NA-TA03"]))
        schema_columns = list(_load_output_schema())
        assert list(out.columns) == schema_columns + ["extra_col"]

    def test_geometry_and_crs_survive(self):
        out = conform_to_output_schema(_gdf(nin3_hovedtype=["NA-TA03"]))
        assert isinstance(out, gpd.GeoDataFrame)
        assert out.crs.to_epsg() == 25833
        assert out.geometry.iloc[0] == Point(0, 0)


class TestGeometryHash:
    """Identical geometries share the hash; grouping needs no geometry math."""

    def test_identical_geometries_share_the_hash(self):
        from naturkart.nin.utils import geometry_hash_column

        gdf = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(0, 0), Point(1, 1)], crs="EPSG:25833")
        hashes = geometry_hash_column(gdf.geometry)
        assert hashes.iloc[0] == hashes.iloc[1]
        assert hashes.iloc[0] != hashes.iloc[2]
        assert len(hashes.iloc[0]) == 16
