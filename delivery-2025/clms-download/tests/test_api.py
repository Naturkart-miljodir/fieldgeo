"""
Tests for CLMS API client.
"""

from pathlib import Path
import tempfile

from clms_download.clms import CLMSClient


class TestCLMSClient:
    """Test CLMS API client."""

    def test_client_initialization(self):
        """Test client can be initialized."""
        client = CLMSClient()
        assert client.base_url == "https://land.copernicus.eu"
        assert client.auth is not None

    def test_search_datasets_no_params(self):
        """Test searching datasets without parameters."""
        client = CLMSClient()
        datasets = client.search_datasets()

        assert isinstance(datasets, list)
        assert len(datasets) > 0

        # Check dataset structure
        dataset = datasets[0]
        assert "uid" in dataset
        assert "title" in dataset
        assert "description" in dataset
        assert "formats" in dataset
        assert "download_info" in dataset

    def test_search_datasets_with_search_term(self):
        """Test searching datasets with search term."""
        client = CLMSClient()
        datasets = client.search_datasets(search_term="Season Maximum")

        assert isinstance(datasets, list)
        assert len(datasets) > 0

        # Check that search term is found in results
        found_match = False
        for dataset in datasets:
            if "season maximum" in dataset["title"].lower():
                found_match = True
                break
        assert found_match

    def test_search_datasets_with_country(self):
        """Test searching datasets with country filter."""
        client = CLMSClient()
        datasets = client.search_datasets(country="NO")

        assert isinstance(datasets, list)
        assert len(datasets) >= 0  # May be empty or have results

    def test_query_dataset(self):
        """Test querying specific dataset."""
        client = CLMSClient()
        features = client.query_dataset(
            dataset_uid="clms-hrvpp-vi-smv-10m-europe-yearly", country="NO"
        )

        assert isinstance(features, list)
        assert len(features) > 0

        # Check feature structure
        feature = features[0]
        assert "dataset_uid" in feature
        assert "year" in feature
        assert "filename" in feature
        assert "download_url" in feature
        assert "file_size" in feature
        assert "geometry" in feature

    def test_query_dataset_with_bbox(self):
        """Test querying dataset with bounding box."""
        client = CLMSClient()
        bbox = [5.0, 58.0, 10.0, 62.0]

        features = client.query_dataset(
            dataset_uid="clms-hrvpp-vi-smv-10m-europe-yearly", bbox=bbox
        )

        assert isinstance(features, list)
        assert len(features) > 0

    def test_query_dataset_with_dates(self):
        """Test querying dataset with date filters."""
        client = CLMSClient()

        features = client.query_dataset(
            dataset_uid="clms-hrvpp-vi-smv-10m-europe-yearly",
            start_date="2020-01-01",
            end_date="2022-12-31",
        )

        assert isinstance(features, list)
        assert len(features) > 0

        # Check that years are within the specified range
        for feature in features:
            year = int(feature["year"])
            assert 2020 <= year <= 2022

    def test_save_to_geopackage(self):
        """Test saving features to geopackage."""
        client = CLMSClient()

        # Get some features
        features = client.query_dataset(
            dataset_uid="clms-hrvpp-vi-smv-10m-europe-yearly",
            country="NO",
            return_details=False,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_save.gpkg"

            client.save_to_geopackage(features, output_path)

            assert output_path.exists()

            # Verify we can read it back
            import geopandas as gpd

            gdf = gpd.read_file(output_path)

            assert len(gdf) == len(features)
            assert "geometry" in gdf.columns
            assert "dataset_uid" in gdf.columns

    def test_get_country_bounds(self):
        """Test getting country bounds."""
        client = CLMSClient()

        # Test known country
        bounds = client.get_country_bounds("NO")
        assert bounds is not None
        assert len(bounds) == 4
        assert bounds[0] < bounds[2]  # minx < maxx
        assert bounds[1] < bounds[3]  # miny < maxy

        # Test unknown country
        bounds = client.get_country_bounds("ZZ")
        assert bounds is None

    def test_mock_datasets_structure(self):
        """Test that mock datasets have expected structure."""
        client = CLMSClient()
        datasets = client._get_mock_datasets()

        assert len(datasets) >= 1

        for dataset in datasets:
            assert "uid" in dataset
            assert "title" in dataset
            assert "description" in dataset
            assert "formats" in dataset
            assert "download_info" in dataset
            assert isinstance(dataset["formats"], list)
            assert isinstance(dataset["download_info"], list)

    def test_mock_features_structure(self):
        """Test that mock features have expected structure."""
        client = CLMSClient()
        features = client._get_mock_features(dataset_uid="test-dataset", country="NO")

        assert len(features) > 0

        for feature in features:
            assert "dataset_uid" in feature
            assert "year" in feature
            assert "filename" in feature
            assert "download_url" in feature
            assert "file_size" in feature
            assert "checksum" in feature
            assert "geometry" in feature
            assert feature["geometry"] is not None
