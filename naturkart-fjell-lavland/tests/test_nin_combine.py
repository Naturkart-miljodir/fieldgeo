"""Tests for the registration-conflict QC of the combine step."""

import geopandas as gpd
from shapely.geometry import Point

from naturkart.nin.combine import find_registration_conflicts


class TestFindRegistrationConflicts:
    """Independent same-geometry disagreements that coverage can't explain."""

    @staticmethod
    def _gdf(hovedtyper, hashes, registrations, coverages):
        n = len(hovedtyper)
        return gpd.GeoDataFrame(
            {
                "nin3_hovedtype": hovedtyper,
                "geometry_hash": hashes,
                "registration_id": registrations,
                "nin_coverage_pct": coverages,
                "dataset_id": ["d"] * n,
                "polygon_id": [f"p{i}" for i in range(n)],
                "geometry": [Point(i, i) for i in range(n)],
            },
            crs="EPSG:25833",
        )

    def test_shareless_independent_disagreement_is_flagged(self):
        gdf = self._gdf(["NA-TA01", "NA-TB01"], ["g1", "g1"], ["r1", "r2"], [None, None])
        conflicts = find_registration_conflicts(gdf)
        assert len(conflicts) == 1
        assert sorted(conflicts[0]["hovedtyper"]) == ["NA-TA01", "NA-TB01"]

    def test_single_registration_mosaic_is_not_flagged(self):
        gdf = self._gdf(["NA-TA01", "NA-TB01"], ["g1", "g1"], ["r1", "r1"], [None, None])
        assert find_registration_conflicts(gdf) == []

    def test_coverage_explained_mosaic_is_not_flagged(self):
        gdf = self._gdf(["NA-TA01", "NA-TB01"], ["g1", "g1"], ["r1", "r2"], [70.0, 30.0])
        assert find_registration_conflicts(gdf) == []

    def test_overclaiming_coverages_are_flagged(self):
        gdf = self._gdf(["NA-TA01", "NA-TB01"], ["g1", "g1"], ["r1", "r2"], [100.0, 80.0])
        assert len(find_registration_conflicts(gdf)) == 1

    def test_report_includes_survey_dates(self):
        gdf = self._gdf(["NA-TA01", "NA-TB01"], ["g1", "g1"], ["r1", "r2"], [None, None])
        gdf["survey_date"] = ["2019-05-01", None]
        conflicts = find_registration_conflicts(gdf)
        assert conflicts[0]["survey_dates"] == ["2019-05-01", None]
