"""Common fixtures for integration tests."""

import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from cdse_download.conversion.base_converter import ConversionOptions


@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def conversion_options(temp_dir):
    """Create conversion options for testing."""
    return ConversionOptions(
        output_format="GeoTIFF",
        output_directory=temp_dir / "output",
        overwrite_existing=True,
        preserve_metadata=True,
        compress_output=True,
        validate_output=True,
        cleanup_intermediate=True,
        max_workers=2,
        chunk_size=1024,
    )


@pytest.fixture
def progress_callback():
    """Create mock progress callback."""

    def callback(progress):
        print(f"Progress: {progress.progress_percentage:.1f}%")

    return callback


@pytest.fixture
def mock_stac_client():
    """Create mock STAC client."""
    return Mock()


@pytest.fixture
def mock_odata_client():
    """Create mock OData client."""
    return Mock()
