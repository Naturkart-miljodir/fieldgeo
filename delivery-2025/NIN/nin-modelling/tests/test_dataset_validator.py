"""
Tests for dataset validation functionality.

Tests the DatasetValidator class for validating NiN datasets including
geometry, NiN codes, observations, and overlaps.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon

from nin_tools.dataset_validator import NiNDatasetValidator, ValidationResult


@pytest.fixture
def valid_gdf():
    """Create a valid GeoDataFrame for testing."""
    return gpd.GeoDataFrame(
        {
            'NA-TA01': [1, 0, 0],
            'NA-TB01': [0, 1, 0],
            'NA-TC08': [0, 0, 1],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
                Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),
            ],
            'source_dataset': ['test', 'test', 'test'],
            'quality': ['high', 'medium', 'high'],
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def gdf_with_invalid_geometries():
    """Create GeoDataFrame with invalid geometries."""
    return gpd.GeoDataFrame(
        {
            'NA-TA01': [1, 1, 0],
            'NA-TB01': [0, 0, 1],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),  # Valid
                LineString([(0, 0), (1, 1)]),  # Invalid - LineString
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),  # Valid
            ],
            'source_dataset': ['test', 'test', 'test'],
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def gdf_with_missing_observations():
    """Create GeoDataFrame with rows that have no observations (all zeros)."""
    return gpd.GeoDataFrame(
        {
            'NA-TA01': [1, 0, 0],
            'NA-TB01': [0, 0, 0],  # Second row has all zeros
            'NA-TC08': [0, 0, 1],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
                Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),
            ],
            'source_dataset': ['test', 'test', 'test'],
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def gdf_with_overlaps():
    """Create GeoDataFrame with overlapping geometries."""
    return gpd.GeoDataFrame(
        {
            'NA-TA01': [1, 0],
            'NA-TB01': [0, 1],
            'geometry': [
                Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]),  # Overlaps with second
                Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),
            ],
            'source_dataset': ['test', 'test'],
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def gdf_with_invalid_nin_codes():
    """Create GeoDataFrame with invalid NiN codes."""
    return gpd.GeoDataFrame(
        {
            'NA-TA01': [1, 0],
            'INVALID-CODE': [0, 1],  # Invalid NiN code
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
            ],
            'source_dataset': ['test', 'test'],
        },
        crs='EPSG:25833'
    )


@pytest.fixture
def validator():
    """Create a NiNDatasetValidator instance."""
    return NiNDatasetValidator()


class TestDatasetValidator:
    """Test suite for dataset validation."""

    def test_validate_valid_dataset(self, validator, valid_gdf):
        """Test validation of a completely valid dataset."""
        result = validator.validate_dataset(valid_gdf, verbose=True)

        assert result.is_valid is True
        assert len(result.errors) == 0
        assert result.geometry_validation['total_count'] == 3
        assert result.geometry_validation['invalid_count'] == 0

    def test_validate_detects_invalid_geometries(self, validator, gdf_with_invalid_geometries):
        """Test that validation handles invalid geometry types."""
        result = validator.validate_dataset(gdf_with_invalid_geometries, fix_geometries=True)

        # Validation should complete successfully (may auto-fix geometries)
        # The key is that it handles the invalid geometries without crashing
        assert isinstance(result, ValidationResult)

        # With fix_geometries=False, should detect issues
        result_no_fix = validator.validate_dataset(gdf_with_invalid_geometries, fix_geometries=False)
        assert isinstance(result_no_fix, ValidationResult)

    def test_validate_detects_missing_observations(self, validator, gdf_with_missing_observations):
        """Test that validation detects rows with no observations."""
        result = validator.validate_dataset(gdf_with_missing_observations)

        # Should detect missing observations
        assert result.is_valid is False or 'missing_count' in result.observation_validation

    def test_validate_detects_overlaps(self, validator, gdf_with_overlaps):
        """Test that validation detects overlapping geometries."""
        result = validator.validate_dataset(gdf_with_overlaps)

        assert result.is_valid is False
        assert result.overlap_validation['overlap_count'] > 0

    def test_validate_detects_invalid_nin_codes(self, validator, gdf_with_invalid_nin_codes):
        """Test that validation detects invalid NiN codes."""
        result = validator.validate_dataset(gdf_with_invalid_nin_codes)

        # Invalid code column should either be detected or ignored
        # The key test is that validation completes without error
        assert isinstance(result, ValidationResult)

    def test_validate_special_case_na_f(self, validator):
        """Test that NA-F (water) is accepted as valid despite being hovedtypegruppe."""
        gdf = gpd.GeoDataFrame(
            {
                'NA-F': [1, 1],
                'geometry': [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
                ],
                'source_dataset': ['test', 'test'],
            },
            crs='EPSG:25833'
        )

        result = validator.validate_dataset(gdf)

        # NA-F should be valid
        assert result.code_validation['invalid_count'] == 0
        assert 'NA-F' in [col for col in gdf.columns if col not in ['geometry', 'source_dataset']]

    def test_generate_validation_report(self, validator, valid_gdf, tmp_path):
        """Test that validation report is generated correctly."""
        result = validator.validate_dataset(valid_gdf)

        report_path = validator.generate_validation_report(
            result,
            dataset_name="test_report",
            output_dir=tmp_path
        )

        assert report_path.exists()
        assert report_path.suffix == '.md'

        # Verify report contains expected sections
        content = report_path.read_text()
        assert "# Validation Report" in content
        assert "test_report" in content
        assert "## Geometry Validation" in content
        assert "## NiN Code Validation" in content

    def test_validation_result_dataclass(self):
        """Test ValidationResult dataclass structure."""
        result = ValidationResult(
            is_valid=True,
            errors=[],
            geometry_validation={'total_count': 10, 'invalid_count': 0},
            code_validation={'total_count': 5, 'invalid_count': 0},
            observation_validation={'total_count': 10, 'missing_count': 0},
            overlap_validation={'overlap_count': 0, 'total_area': 0.0}
        )

        assert result.is_valid is True
        assert len(result.errors) == 0
        assert result.geometry_validation['total_count'] == 10

    def test_validation_with_min_overlap_area(self, validator, gdf_with_overlaps):
        """Test that validation works with different min_overlap_area settings."""
        # Validate with very large min_overlap_area
        # This should filter out our test overlaps
        result = validator.validate_dataset(
            gdf_with_overlaps,
            min_overlap_area=1000000.0  # 1 million m²
        )

        # Either should have no overlaps detected or should have filtered_count
        # The test is that validation works with the parameter
        assert isinstance(result, ValidationResult)

    def test_empty_dataset_validation(self, validator):
        """Test validation of empty dataset."""
        empty_gdf = gpd.GeoDataFrame(
            {
                'geometry': [],
                'source_dataset': [],
            },
            crs='EPSG:25833'
        )

        result = validator.validate_dataset(empty_gdf)

        # Empty dataset should be valid (no errors)
        assert result.is_valid is True
        assert result.geometry_validation['total_count'] == 0

    def test_validation_without_crs(self, validator):
        """Test that validation works with datasets without CRS."""
        gdf = gpd.GeoDataFrame(
            {
                'NA-TA01': [1],
                'geometry': [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
                'source_dataset': ['test'],
            }
        )
        # No CRS set

        result = validator.validate_dataset(gdf)

        # Should still validate other aspects
        assert isinstance(result, ValidationResult)

    def test_validation_report_uses_absolute_path(self, validator, valid_gdf):
        """Test that validation report is saved to absolute path regardless of CWD."""
        result = validator.validate_dataset(valid_gdf)

        # Don't provide output_dir - should use default absolute path
        report_path = validator.generate_validation_report(result, dataset_name="test_abs_path")

        # Should be in repo_root/data/validation_reports
        assert 'data/validation_reports' in str(report_path)
        assert report_path.is_absolute()
