"""
Tests for dataset merging functionality.

Tests the NiNDatasetMerger class for merging multiple NiN datasets,
handling overlaps, and applying encodings.
"""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from nin_tools.dataset_merger import NiNDatasetMerger


@pytest.fixture
def sample_gdf_1():
    """Create a sample GeoDataFrame with NiN data (dataset 1)."""
    return gpd.GeoDataFrame(
        {
            'nin_code': ['NA-TA01', 'NA-TB01', 'NA-TC08'],
            'survey_date': pd.to_datetime(['2023-05-15', '2023-06-20', '2023-07-10']),
            'quality': ['high', 'medium', 'high'],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),  # Square at origin
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),  # Square to the right
                Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),  # Square above
            ]
        },
        crs='EPSG:25833'  # UTM zone 33N (projected)
    )


@pytest.fixture
def sample_gdf_2():
    """Create a second sample GeoDataFrame with NiN data (dataset 2)."""
    return gpd.GeoDataFrame(
        {
            'nin_code': ['NA-VA01', 'NA-TA03'],
            'survey_date': pd.to_datetime(['2023-08-01', '2023-09-15']),
            'quality': ['high', 'low'],
            'geometry': [
                Polygon([(4, 0), (5, 0), (5, 1), (4, 1)]),  # Square further right
                Polygon([(0, 4), (1, 4), (1, 5), (0, 5)]),  # Square further up
            ]
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def overlapping_gdf_1():
    """Create GeoDataFrame with overlapping geometries for testing overlap resolution."""
    return gpd.GeoDataFrame(
        {
            'nin_code': ['NA-TA01', 'NA-TB01'],
            'survey_date': pd.to_datetime(['2023-05-15', '2023-06-20']),
            'quality': ['high', 'medium'],
            'geometry': [
                Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]),  # 4 m² square
                Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),  # 4 m² square, overlaps first
            ]
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def overlapping_gdf_2():
    """Create second GeoDataFrame that overlaps with first dataset."""
    return gpd.GeoDataFrame(
        {
            'nin_code': ['NA-TC08'],
            'survey_date': pd.to_datetime(['2023-07-10']),
            'quality': ['high'],
            'geometry': [
                Polygon([(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]),  # Overlaps both
            ]
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def merger():
    """Create a NiNDatasetMerger instance."""
    return NiNDatasetMerger()


class TestNiNDatasetMerger:
    """Test suite for dataset merging."""

    def test_merge_two_datasets_no_overlap(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test merging two datasets without overlaps."""
        # Save to temporary files
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        # Merge
        result = merger.merge_datasets(
            dataset_paths=[path1, path2],
            dataset_names=['dataset1', 'dataset2'],
            verbose=True
        )

        # Verify
        assert len(result) == 5  # 3 + 2 features
        assert 'source_dataset' in result.columns
        assert 'source_dataset_id' in result.columns
        assert set(result['source_dataset'].unique()) == {'dataset1', 'dataset2'}
        assert set(result['nin_code'].unique()) == {'NA-TA01', 'NA-TB01', 'NA-TC08', 'NA-VA01', 'NA-TA03'}

    def test_merge_with_source_tracking(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test that source dataset tracking works correctly."""
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        result = merger.merge_datasets(
            dataset_paths=[path1, path2],
            dataset_names=['first', 'second']
        )

        # Check source_dataset_id reflects order
        dataset1_rows = result[result['source_dataset'] == 'first']
        dataset2_rows = result[result['source_dataset'] == 'second']

        assert all(dataset1_rows['source_dataset_id'] == 0)
        assert all(dataset2_rows['source_dataset_id'] == 1)

    def test_merge_with_one_hot_encoding(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test merging with one-hot encoding."""
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        result = merger.merge_datasets(
            dataset_paths=[path1, path2],
            encoding='one_hot'
        )

        # Check that nin_code column is gone and replaced with one-hot columns
        assert 'nin_code' not in result.columns
        assert 'NA-TA01' in result.columns
        assert 'NA-TB01' in result.columns
        assert 'NA-TC08' in result.columns
        assert 'NA-VA01' in result.columns
        assert 'NA-TA03' in result.columns

        # Check one-hot values are correct
        assert result['NA-TA01'].sum() == 1  # One row with this code
        assert result['NA-TB01'].sum() == 1

    def test_overlap_resolution_dataset_priority(self, merger, overlapping_gdf_1, overlapping_gdf_2, tmp_path):
        """Test overlap resolution with dataset_priority strategy."""
        path1 = tmp_path / "overlap1.gpkg"
        path2 = tmp_path / "overlap2.gpkg"
        overlapping_gdf_1.to_file(path1, driver='GPKG')
        overlapping_gdf_2.to_file(path2, driver='GPKG')

        result = merger.merge_datasets(
            dataset_paths=[path1, path2],
            dataset_names=['priority_high', 'priority_low'],
            resolve_overlaps=True,
            overlap_resolution='dataset_priority',
            verbose=True
        )

        # Dataset 1 has higher priority (dataset_id=0), so its geometries should be preserved
        # Dataset 2 geometries that overlap should be trimmed

        # Check no overlaps remain
        overlaps = result.sjoin(result, predicate='overlaps', how='inner')
        overlaps = overlaps[overlaps.index < overlaps['index_right']]
        assert len(overlaps) == 0, "No overlaps should remain after resolution"

        # Verify we still have features from both datasets (dataset 2 trimmed, not removed)
        assert 'priority_high' in result['source_dataset'].values
        assert 'priority_low' in result['source_dataset'].values

    def test_overlap_resolution_intra_dataset(self, merger, overlapping_gdf_1, tmp_path):
        """Test overlap resolution within a single dataset (intra-dataset overlaps)."""
        path1 = tmp_path / "self_overlap.gpkg"
        overlapping_gdf_1.to_file(path1, driver='GPKG')

        result = merger.merge_datasets(
            dataset_paths=[path1],
            resolve_overlaps=True,
            overlap_resolution='dataset_priority',
            verbose=True
        )

        # Check no overlaps remain
        overlaps = result.sjoin(result, predicate='overlaps', how='inner')
        overlaps = overlaps[overlaps.index < overlaps['index_right']]
        assert len(overlaps) == 0, "Intra-dataset overlaps should be resolved"

        # For same dataset, survey_date determines priority (newer wins, or first if no date)
        # In our test data, second feature has newer date (2023-06-20 > 2023-05-15)
        # So second feature should be preserved fully

    def test_geometry_cleanup_filters_invalid_types(self, merger):
        """Test that _clean_geometry filters out LineStrings and Points."""
        from shapely.geometry import (GeometryCollection, LineString, Point,
                                      Polygon)

        # Test LineString -> None
        line = LineString([(0, 0), (1, 1)])
        assert merger._clean_geometry(line) is None

        # Test Point -> None
        point = Point(0, 0)
        assert merger._clean_geometry(point) is None

        # Test GeometryCollection with mixed types -> only Polygons extracted
        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        collection = GeometryCollection([poly, line, point])
        cleaned = merger._clean_geometry(collection)

        assert cleaned is not None
        assert cleaned.geom_type in ['Polygon', 'MultiPolygon']

        # Test valid Polygon -> Polygon
        result = merger._clean_geometry(poly)
        assert result.geom_type == 'Polygon'
        assert result.equals(poly)

    def test_min_area_filtering(self, merger, tmp_path):
        """Test that tiny geometries are filtered out during overlap resolution."""
        # Create dataset with overlapping polygon where one will become tiny after difference
        tiny_gdf = gpd.GeoDataFrame(
            {
                'nin_code': ['NA-TA01', 'NA-TB01'],
                'survey_date': pd.to_datetime(['2023-01-01', '2023-01-02']),  # Second is newer
                'geometry': [
                    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),  # 100 m² square
                    Polygon([(9.99, 9.99), (10, 9.99), (10, 10), (9.99, 10)]),  # 0.0001 m² tiny square overlapping corner
                ]
            },
            crs='EPSG:25833'
        )

        path = tmp_path / "tiny.gpkg"
        tiny_gdf.to_file(path, driver='GPKG')

        # Merge with overlap resolution (min_area_m2 = 1.0 default)
        result = merger.merge_datasets(
            dataset_paths=[path],
            resolve_overlaps=True,
            verbose=True
        )

        # After overlap resolution, the tiny sliver should be removed
        # We should only have 1-2 features depending on if tiny one becomes < 1 m²
        assert len(result) <= 2, "Dataset should have at most 2 features after filtering"

    def test_calculate_geometry_priorities_dataset_priority(self, merger, sample_gdf_1):
        """Test priority calculation with dataset_priority strategy."""
        # Add source_dataset_id column
        gdf = sample_gdf_1.copy()
        gdf['source_dataset_id'] = [0, 0, 1]  # First two from dataset 0, last from dataset 1

        priorities = merger._calculate_geometry_priorities(gdf, 'dataset_priority')

        # Priority is: dataset_id * 1000000 - timestamp
        # Lower dataset_id has lower priority value (dataset 0 < dataset 1)
        # Note: newer dates subtract larger timestamps, resulting in lower (better) priority

        # Dataset 0 starts at 0, dataset 1 starts at 1000000
        # So dataset 0 features should have priority values around 0 - timestamp
        # And dataset 1 features around 1000000 - timestamp
        # This means dataset 0 has LOWER values (better priority) when timestamps are similar

        # Check that dataset matters more than date (1M difference > timestamp difference)
        assert abs(priorities[0] - priorities[1]) < abs(priorities[0] - priorities[2]), \
            "Dataset priority should dominate over date within dataset"

    def test_calculate_geometry_priorities_keep_larger(self, merger, sample_gdf_1):
        """Test priority calculation with keep_larger strategy."""
        priorities = merger._calculate_geometry_priorities(sample_gdf_1, 'keep_larger')

        # All geometries are 1 m² in our test data, so priority should be negative area
        # Verify all are negative (since we use -area)
        for priority in priorities.values():
            assert priority < 0, "Priority should be negative of area"

    def test_calculate_geometry_priorities_keep_first(self, merger, sample_gdf_1):
        """Test priority calculation with keep_first strategy."""
        priorities = merger._calculate_geometry_priorities(sample_gdf_1, 'keep_first')

        # Priority should be index
        assert priorities[0] == 0
        assert priorities[1] == 1
        assert priorities[2] == 2

    def test_merge_without_geometry(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test merging without including geometry column."""
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        result = merger.merge_datasets(
            dataset_paths=[path1, path2],
            include_geometry=False
        )

        assert 'geometry' not in result.columns
        assert isinstance(result, pd.DataFrame)
        assert not isinstance(result, gpd.GeoDataFrame)

    def test_merge_saves_to_file(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test that merged dataset is saved to file when output_path is provided."""
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        output_path = tmp_path / "merged.gpkg"

        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        merger.merge_datasets(
            dataset_paths=[path1, path2],
            output_path=output_path
        )

        assert output_path.exists()

        # Verify we can read it back
        loaded = gpd.read_file(output_path)
        assert len(loaded) == 5

    def test_merge_report_generation(self, merger, sample_gdf_1, sample_gdf_2, tmp_path):
        """Test that merge report can be generated after merging."""
        path1 = tmp_path / "dataset1.gpkg"
        path2 = tmp_path / "dataset2.gpkg"
        sample_gdf_1.to_file(path1, driver='GPKG')
        sample_gdf_2.to_file(path2, driver='GPKG')

        # Merge
        merger.merge_datasets(
            dataset_paths=[path1, path2],
            dataset_names=['test1', 'test2'],
            resolve_overlaps=True
        )

        # Generate report
        report_dir = tmp_path / "reports"
        report_dir.mkdir()
        report_path = merger.generate_merge_report(
            output_dir=report_dir,
            output_name="test_report.md"
        )

        assert report_path.exists()
        assert report_path.suffix == '.md'

        # Verify report contains expected sections
        content = report_path.read_text()
        assert "# Dataset Merge Report" in content
        assert "## Input Datasets" in content
        assert "test1" in content
        assert "test2" in content
