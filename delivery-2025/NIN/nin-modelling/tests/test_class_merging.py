"""
Tests for class merging functionality in DatasetHarmonizer.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from nin_tools.dataset_harmonizer import DatasetHarmonizer


@pytest.fixture
def sample_gdf():
    """Create a sample GeoDataFrame with various NiN codes for testing."""
    data = {
        'nin_code': ['NA-TE05', 'NA-TE05', 'NA-VE01', 'NA-T1', 'NA-T2', 'NA-T3'],
        'nin_name': ['Type 1', 'Type 1', 'Type 2', 'Type 3', 'Type 4', 'Type 5'],
        'polygon_id': ['p1', 'p2', 'p3', 'p4', 'p5', 'p6'],
        'dataset_id': ['test'] * 6,
        'geometry': [Point(i, i) for i in range(6)]
    }
    return gpd.GeoDataFrame(data, crs='EPSG:25833')


@pytest.fixture
def harmonizer():
    """Create a DatasetHarmonizer instance."""
    return DatasetHarmonizer()


class TestBasicClassMerging:
    """Test basic class merging functionality."""

    def test_merge_two_classes(self, harmonizer, sample_gdf):
        """Test merging two simple classes."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Check that both classes are now merged
        assert 'NA-TE05|NA-VE01' in result['nin_code'].values
        assert 'NA-TE05' not in result['nin_code'].values
        assert 'NA-VE01' not in result['nin_code'].values

        # Check counts
        merged_count = (result['nin_code'] == 'NA-TE05|NA-VE01').sum()
        assert merged_count == 3  # 2 TE05 + 1 VE01

    def test_merge_three_classes(self, harmonizer, sample_gdf):
        """Test merging three classes."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-T1', 'NA-T2', 'NA-T3']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Check that all three classes are now merged
        assert 'NA-T1|NA-T2|NA-T3' in result['nin_code'].values
        assert 'NA-T1' not in result['nin_code'].values
        assert 'NA-T2' not in result['nin_code'].values
        assert 'NA-T3' not in result['nin_code'].values

        # Check counts
        merged_count = (result['nin_code'] == 'NA-T1|NA-T2|NA-T3').sum()
        assert merged_count == 3

    def test_multiple_merge_groups(self, harmonizer, sample_gdf):
        """Test multiple independent merge operations."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01'],
                    ['NA-T1', 'NA-T2']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Check both merge groups
        assert 'NA-TE05|NA-VE01' in result['nin_code'].values
        assert 'NA-T1|NA-T2' in result['nin_code'].values
        assert 'NA-T3' in result['nin_code'].values  # Should remain unchanged

        # Check counts
        assert (result['nin_code'] == 'NA-TE05|NA-VE01').sum() == 3
        assert (result['nin_code'] == 'NA-T1|NA-T2').sum() == 2
        assert (result['nin_code'] == 'NA-T3').sum() == 1

    def test_alphabetical_sorting(self, harmonizer, sample_gdf):
        """Test that merged labels are alphabetically sorted."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-VE01', 'NA-TE05']  # Reverse alphabetical order
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should be sorted: TE05 comes before VE01
        assert 'NA-TE05|NA-VE01' in result['nin_code'].values
        assert 'NA-VE01|NA-TE05' not in result['nin_code'].values


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_no_postprocessing_config(self, harmonizer, sample_gdf):
        """Test that nothing happens without postprocessing config."""
        config = {'dataset_name': 'test'}

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should return unchanged
        assert result['nin_code'].equals(sample_gdf['nin_code'])

    def test_empty_merge_classes(self, harmonizer, sample_gdf):
        """Test empty merge_classes list."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': []
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should return unchanged
        assert result['nin_code'].equals(sample_gdf['nin_code'])

    def test_missing_nin_code_column(self, harmonizer):
        """Test behavior when nin_code column is missing."""
        gdf = gpd.GeoDataFrame({
            'polygon_id': ['p1', 'p2'],
            'geometry': [Point(0, 0), Point(1, 1)]
        }, crs='EPSG:25833')

        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [['NA-TE05', 'NA-VE01']]
            }
        }

        result = harmonizer._merge_classes(gdf, config)

        # Should return unchanged without errors
        assert len(result) == 2

    def test_nonexistent_classes(self, harmonizer, sample_gdf):
        """Test merging classes that don't exist in the data."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-NONEXISTENT1', 'NA-NONEXISTENT2']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should return unchanged (no occurrences found)
        assert result['nin_code'].equals(sample_gdf['nin_code'])

    def test_partial_match(self, harmonizer, sample_gdf):
        """Test merging where only some classes exist."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-NONEXISTENT']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Only NA-TE05 should be renamed to merged label
        merged_label = 'NA-NONEXISTENT|NA-TE05'  # Alphabetically sorted
        assert merged_label in result['nin_code'].values
        assert (result['nin_code'] == merged_label).sum() == 2  # Only the 2 TE05 entries

    def test_single_code_in_group(self, harmonizer, sample_gdf):
        """Test that single-code groups are skipped with warning."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05']  # Only one code
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should skip this group and return unchanged
        assert result['nin_code'].equals(sample_gdf['nin_code'])

    def test_invalid_merge_group_type(self, harmonizer, sample_gdf):
        """Test that non-list merge groups are skipped."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    'NA-TE05',  # Should be a list
                    ['NA-T1', 'NA-T2']  # Valid
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # Should process the valid group and skip the invalid one
        assert 'NA-T1|NA-T2' in result['nin_code'].values
        assert 'NA-TE05' in result['nin_code'].values  # Unchanged


class TestReporting:
    """Test report tracking functionality."""

    def test_report_tracking(self, harmonizer, sample_gdf):
        """Test that merge operations are tracked in report."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01']
                ]
            }
        }

        report = {}
        harmonizer._merge_classes(sample_gdf, config, report)

        # Check report structure
        assert 'class_merging' in report
        assert report['class_merging']['performed'] is True
        assert report['class_merging']['total_merged'] == 3
        assert report['class_merging']['merge_groups_count'] == 1

        # Check merge operations details
        merge_ops = report['class_merging']['merge_operations']
        assert 'NA-TE05|NA-VE01' in merge_ops
        assert merge_ops['NA-TE05|NA-VE01']['NA-TE05'] == 2
        assert merge_ops['NA-TE05|NA-VE01']['NA-VE01'] == 1

    def test_report_multiple_groups(self, harmonizer, sample_gdf):
        """Test report tracking for multiple merge groups."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01'],
                    ['NA-T1', 'NA-T2']
                ]
            }
        }

        report = {}
        harmonizer._merge_classes(sample_gdf, config, report)

        # Check totals
        assert report['class_merging']['total_merged'] == 5  # 3 + 2
        assert report['class_merging']['merge_groups_count'] == 2

        # Check individual operations
        merge_ops = report['class_merging']['merge_operations']
        assert len(merge_ops) == 2
        assert 'NA-TE05|NA-VE01' in merge_ops
        assert 'NA-T1|NA-T2' in merge_ops


class TestNinNameUpdate:
    """Test that nin_name column is properly updated."""

    def test_nin_name_update(self, harmonizer, sample_gdf):
        """Test that nin_name is updated after merging."""
        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01']
                ]
            }
        }

        result = harmonizer._merge_classes(sample_gdf, config)

        # nin_name should be updated (will be regenerated)
        # Just check that the column still exists
        assert 'nin_name' in result.columns

    def test_nin_name_missing(self, harmonizer):
        """Test behavior when nin_name column is missing."""
        gdf = gpd.GeoDataFrame({
            'nin_code': ['NA-TE05', 'NA-VE01'],
            'polygon_id': ['p1', 'p2'],
            'geometry': [Point(0, 0), Point(1, 1)]
        }, crs='EPSG:25833')

        config = {
            'dataset_name': 'test',
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01']
                ]
            }
        }

        result = harmonizer._merge_classes(gdf, config)

        # Should complete without errors even without nin_name column
        assert 'NA-TE05|NA-VE01' in result['nin_code'].values


class TestIntegration:
    """Test integration with full harmonization pipeline."""

    def test_full_harmonization_with_merge(self, harmonizer):
        """Test that class merging works in full harmonization pipeline."""
        # Create a simple test dataset
        gdf = gpd.GeoDataFrame({
            'hoofdtype_kode': ['NA-TE05', 'NA-TE05', 'NA-VE01'],
            'polygon_id': ['p1', 'p2', 'p3'],
            'geometry': [Point(0, 0), Point(1, 1), Point(2, 2)]
        }, crs='EPSG:25833')

        config = {
            'dataset_name': 'test',
            'nin_version': 'NiN3.0',
            'column_mappings': {
                'geometry': 'geometry',
                'polygon_id': 'polygon_id',
                'hoofdtype_kode': 'nin_code'
            },
            'postprocessing': {
                'merge_classes': [
                    ['NA-TE05', 'NA-VE01']
                ]
            }
        }

        result = harmonizer.harmonize_dataset_from_config(
            gdf=gdf,
            config=config,
            generate_report=False,
            verbose=False
        )

        # Check that merging was applied
        assert 'NA-TE05|NA-VE01' in result['nin_code'].values
        assert (result['nin_code'] == 'NA-TE05|NA-VE01').sum() == 3
        assert 'NA-TE05' not in result['nin_code'].values
        assert 'NA-VE01' not in result['nin_code'].values
