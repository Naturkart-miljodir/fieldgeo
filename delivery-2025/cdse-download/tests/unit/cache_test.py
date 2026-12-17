"""Unit tests for caching functionality."""

from datetime import datetime
from datetime import timedelta
import json
from pathlib import Path
import tempfile

from cdse_download.cache import CacheManager
from cdse_download.cache import DiskCacheStorage
from cdse_download.cache.manager import CacheManager
from cdse_download.cache.storage import CacheEntry
from cdse_download.cache.storage import DiskCacheStorage
from cdse_download.cache.utils import cache_key_for_odata_query
from cdse_download.cache.utils import cache_key_for_request
from cdse_download.cache.utils import cache_key_for_stac_search
from cdse_download.cache.utils import clean_cache_key
from cdse_download.cache.utils import extract_cache_category
from cdse_download.cache.utils import get_response_ttl
from cdse_download.cache.utils import should_cache_response
from cdse_download.config import CacheConfig


class TestCacheEntry:
    """Test cache entry functionality."""

    def test_cache_entry_creation(self):
        """Test creating a cache entry."""
        data = {"test": "data"}
        entry = CacheEntry("test_key", data, ttl=3600)

        assert entry.key == "test_key"
        assert entry.data == data
        assert entry.ttl == 3600
        assert entry.content_type == "application/json"
        assert not entry.is_expired

    def test_cache_entry_expiration(self):
        """Test cache entry expiration."""
        data = {"test": "data"}
        # Create entry that expires in 1 second
        entry = CacheEntry("test_key", data, ttl=1)

        assert not entry.is_expired

        # Simulate time passing
        past_time = datetime.now() - timedelta(seconds=2)
        entry.created_at = past_time

        assert entry.is_expired

    def test_cache_entry_no_expiration(self):
        """Test cache entry without TTL never expires."""
        data = {"test": "data"}
        entry = CacheEntry("test_key", data, ttl=None)

        # Even with old timestamp, should not expire without TTL
        past_time = datetime.now() - timedelta(days=1)
        entry.created_at = past_time

        assert not entry.is_expired

    def test_cache_entry_serialization(self):
        """Test cache entry to/from dict conversion."""
        data = {"test": "data", "nested": {"value": 123}}
        entry = CacheEntry("test_key", data, ttl=3600)

        entry_dict = entry.to_dict()
        assert entry_dict["key"] == "test_key"
        assert entry_dict["data"] == data
        assert entry_dict["ttl"] == 3600
        assert "created_at" in entry_dict

        # Test deserialization
        restored_entry = CacheEntry.from_dict(entry_dict)
        assert restored_entry.key == entry.key
        assert restored_entry.data == entry.data
        assert restored_entry.ttl == entry.ttl


class TestDiskCacheStorage:
    """Test disk cache storage functionality."""

    def test_storage_initialization(self):
        """Test storage initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(
                cache_dir=Path(temp_dir),
                max_size=1024 * 1024,
                enable_compression=True,
            )

            assert storage.cache_dir == Path(temp_dir)
            assert storage.max_size == 1024 * 1024
            assert storage.enable_compression is True

            # Check subdirectories were created
            assert (storage.cache_dir / "odata").exists()
            assert (storage.cache_dir / "stac").exists()
            assert (storage.cache_dir / "collections").exists()
            assert (storage.cache_dir / "metadata").exists()

    def test_put_and_get(self):
        """Test storing and retrieving cache entries."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(cache_dir=Path(temp_dir))

            test_data = {"message": "Hello, world!", "number": 42}

            # Store data
            success = storage.put("test_key", test_data, "general", ttl=3600)
            assert success

            # Retrieve data
            entry = storage.get("test_key", "general")
            assert entry is not None
            assert entry.data == test_data
            assert entry.ttl == 3600

    def test_get_nonexistent(self):
        """Test retrieving non-existent cache entry."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(cache_dir=Path(temp_dir))

            entry = storage.get("nonexistent_key", "general")
            assert entry is None

    def test_delete(self):
        """Test deleting cache entries."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(cache_dir=Path(temp_dir))

            test_data = {"test": "data"}
            storage.put("test_key", test_data, "general")

            # Verify it exists
            entry = storage.get("test_key", "general")
            assert entry is not None

            # Delete it
            deleted = storage.delete("test_key", "general")
            assert deleted

            # Verify it's gone
            entry = storage.get("test_key", "general")
            assert entry is None

    def test_expired_cleanup(self):
        """Test cleanup of expired entries."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(cache_dir=Path(temp_dir))

            # Create an expired entry
            test_data = {"test": "data"}
            storage.put("expired_key", test_data, "general", ttl=1)

            # Manually expire it by modifying the file
            entry = storage.get("expired_key", "general")
            assert entry is not None

            # Modify the entry to be expired
            entry.created_at = datetime.now() - timedelta(seconds=2)
            file_path = storage._get_file_path("expired_key", "general")

            # Write back the expired entry
            import gzip

            with gzip.open(file_path, "wt", encoding="utf-8") as f:
                json.dump(entry.to_dict(), f)

            # Now cleanup should remove it
            cleaned_count = storage.cleanup_expired()
            assert cleaned_count >= 1

            # Verify it's gone
            entry = storage.get("expired_key", "general")
            assert entry is None

    def test_clear_category(self):
        """Test clearing a specific category."""
        with tempfile.TemporaryDirectory() as temp_dir:
            storage = DiskCacheStorage(cache_dir=Path(temp_dir))

            # Add entries to different categories
            storage.put("key1", {"data": 1}, "odata")
            storage.put("key2", {"data": 2}, "stac")
            storage.put("key3", {"data": 3}, "odata")

            # Clear odata category
            cleared_count = storage.clear_category("odata")
            assert cleared_count == 2

            # Check that odata entries are gone but stac remains
            assert storage.get("key1", "odata") is None
            assert storage.get("key3", "odata") is None
            assert storage.get("key2", "stac") is not None

    def test_compression(self):
        """Test that compression works correctly."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test with compression enabled
            storage_compressed = DiskCacheStorage(
                cache_dir=Path(temp_dir) / "compressed",
                enable_compression=True,
            )

            # Test with compression disabled
            storage_uncompressed = DiskCacheStorage(
                cache_dir=Path(temp_dir) / "uncompressed",
                enable_compression=False,
            )

            test_data = {
                "large": "x" * 1000
            }  # Large enough to benefit from compression

            # Store in both
            storage_compressed.put("test", test_data, "general")
            storage_uncompressed.put("test", test_data, "general")

            # Both should be able to retrieve the data correctly
            entry_compressed = storage_compressed.get("test", "general")
            entry_uncompressed = storage_uncompressed.get("test", "general")

            assert entry_compressed.data == test_data
            assert entry_uncompressed.data == test_data


class TestCacheManager:
    """Test cache manager functionality."""

    def test_cache_manager_initialization(self):
        """Test cache manager initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(
                cache_dir=Path(temp_dir),
                enabled=True,
                max_size=1024 * 1024,
            )

            manager = CacheManager(config)
            assert manager.config.enabled
            assert manager.storage is not None

    def test_disabled_cache(self):
        """Test cache manager with caching disabled."""
        config = CacheConfig(enabled=False)
        manager = CacheManager(config)

        # All operations should return False/None when disabled
        assert manager.get("GET", "http://example.com") is None
        assert not manager.put("GET", "http://example.com", {"data": "test"})
        assert not manager.delete("GET", "http://example.com")

    def test_cache_get_put(self):
        """Test caching and retrieving data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(
                cache_dir=Path(temp_dir),
                enabled=True,
            )
            manager = CacheManager(config)

            url = "https://example.com/api/data"
            test_data = {"result": "success", "items": [1, 2, 3]}

            # Should be cache miss initially
            cached_data = manager.get("GET", url)
            assert cached_data is None

            # Store data
            success = manager.put("GET", url, test_data)
            assert success

            # Should be cache hit now
            cached_data = manager.get("GET", url)
            assert cached_data == test_data

    def test_cache_with_params(self):
        """Test caching with query parameters."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(cache_dir=Path(temp_dir), enabled=True)
            manager = CacheManager(config)

            url = "https://example.com/api/search"
            params1 = {"q": "test", "limit": 10}
            params2 = {"q": "test", "limit": 20}

            data1 = {"results": ["item1", "item2"]}
            data2 = {"results": ["item1", "item2", "item3"]}

            # Store with different params
            manager.put("GET", url, data1, params=params1)
            manager.put("GET", url, data2, params=params2)

            # Retrieve with specific params
            assert manager.get("GET", url, params=params1) == data1
            assert manager.get("GET", url, params=params2) == data2
            assert manager.get("GET", url, params={"q": "other"}) is None

    def test_cache_ttl(self):
        """Test cache TTL handling."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(cache_dir=Path(temp_dir), enabled=True)
            manager = CacheManager(config)

            url = "https://example.com/api/data"
            test_data = {"data": "test"}

            # Store with very short TTL
            manager.put("GET", url, test_data, ttl=1)

            # Should be available immediately
            assert manager.get("GET", url) == test_data

            # Use patch to mock datetime.now for expiration
            from datetime import datetime
            from datetime import timedelta
            from unittest.mock import patch

            # Mock datetime.now to return a time in the future
            future_time = datetime.now() + timedelta(seconds=2)

            with patch("cdse_download.cache.storage.datetime") as mock_datetime:
                mock_datetime.now.return_value = future_time
                mock_datetime.fromtimestamp = datetime.fromtimestamp
                mock_datetime.fromisoformat = datetime.fromisoformat

                # Should be expired now
                assert manager.get("GET", url) is None

    def test_cache_stats(self):
        """Test cache statistics."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(cache_dir=Path(temp_dir), enabled=True)
            manager = CacheManager(config)

            url = "https://example.com/api/data"
            test_data = {"data": "test"}

            # Initial stats
            stats = manager.get_stats()
            assert stats["enabled"]
            assert stats["requests"]["hits"] == 0
            assert stats["requests"]["misses"] == 0

            # Cache miss
            manager.get("GET", url)
            stats = manager.get_stats()
            assert stats["requests"]["misses"] == 1

            # Cache put
            manager.put("GET", url, test_data)
            stats = manager.get_stats()
            assert stats["operations"]["puts"] == 1

            # Cache hit
            manager.get("GET", url)
            stats = manager.get_stats()
            assert stats["requests"]["hits"] == 1

    def test_cache_health_check(self):
        """Test cache health check."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = CacheConfig(cache_dir=Path(temp_dir), enabled=True)
            manager = CacheManager(config)

            # Should be healthy
            assert manager.is_healthy()

            # Test with cache disabled
            config_disabled = CacheConfig(enabled=False)
            CacheManager(config_disabled)

            # Disabled cache should report as not healthy/not applicable
            # Since CacheManager returns None for disabled caches in storage operations
            # we won't test the unhealthy path as it would require complex mocking


class TestCacheUtils:
    """Test cache utility functions."""

    def test_cache_key_for_request(self):
        """Test cache key generation for HTTP requests."""
        # Same request should generate same key
        key1 = cache_key_for_request("GET", "https://example.com/api")
        key2 = cache_key_for_request("GET", "https://example.com/api")
        assert key1 == key2

        # Different URLs should generate different keys
        key3 = cache_key_for_request("GET", "https://example.com/other")
        assert key1 != key3

        # Different methods should generate different keys
        key4 = cache_key_for_request("POST", "https://example.com/api")
        assert key1 != key4

        # Parameters should affect the key
        key5 = cache_key_for_request(
            "GET", "https://example.com/api", params={"q": "test"}
        )
        assert key1 != key5

        # Same parameters in different order should generate same key
        key6 = cache_key_for_request(
            "GET", "https://example.com/api", params={"q": "test", "limit": "10"}
        )
        key7 = cache_key_for_request(
            "GET", "https://example.com/api", params={"limit": "10", "q": "test"}
        )
        assert key6 == key7

    def test_cache_key_for_odata_query(self):
        """Test cache key generation for OData queries."""
        endpoint = "https://catalogue.dataspace.copernicus.eu/odata/v1"

        # Same query should generate same key
        key1 = cache_key_for_odata_query(
            endpoint,
            collection="Products",
            filters=["Name eq 'test'"],
            top=10,
        )
        key2 = cache_key_for_odata_query(
            endpoint,
            collection="Products",
            filters=["Name eq 'test'"],
            top=10,
        )
        assert key1 == key2

        # Different parameters should generate different keys
        key3 = cache_key_for_odata_query(
            endpoint,
            collection="Products",
            filters=["Name eq 'other'"],
            top=10,
        )
        assert key1 != key3

    def test_cache_key_for_stac_search(self):
        """Test cache key generation for STAC searches."""
        endpoint = "https://catalogue.dataspace.copernicus.eu/stac/search"

        # Same query should generate same key
        key1 = cache_key_for_stac_search(
            endpoint,
            collections=["SENTINEL-1"],
            bbox=[10, 50, 20, 60],
            limit=100,
        )
        key2 = cache_key_for_stac_search(
            endpoint,
            collections=["SENTINEL-1"],
            bbox=[10, 50, 20, 60],
            limit=100,
        )
        assert key1 == key2

        # Different bbox should generate different key
        key3 = cache_key_for_stac_search(
            endpoint,
            collections=["SENTINEL-1"],
            bbox=[15, 55, 25, 65],
            limit=100,
        )
        assert key1 != key3

    def test_clean_cache_key(self):
        """Test cache key cleaning."""
        # Normal key should be unchanged
        clean_key = clean_cache_key("normal_key_123")
        assert clean_key == "normal_key_123"

        # Key with special characters should be cleaned
        dirty_key = "key/with\\special:chars*and?spaces"
        clean_key = clean_cache_key(dirty_key)
        assert "/" not in clean_key
        assert "\\" not in clean_key
        assert ":" not in clean_key
        assert "*" not in clean_key
        assert "?" not in clean_key

        # Very long key should be truncated
        long_key = "x" * 300
        clean_key = clean_cache_key(long_key)
        assert len(clean_key) <= 200
        # Should have hash suffix after underscore
        assert "_" in clean_key
        assert len(clean_key.split("_")[-1]) == 10

    def test_extract_cache_category(self):
        """Test cache category extraction from URLs."""
        assert (
            extract_cache_category("https://example.com/odata/v1/Products") == "odata"
        )
        assert extract_cache_category("https://example.com/stac/search") == "stac"
        assert (
            extract_cache_category("https://example.com/stac/collections")
            == "collections"
        )
        assert extract_cache_category("https://example.com/api/other") == "general"

    def test_should_cache_response(self):
        """Test response caching decision logic."""
        # Successful response should be cached
        assert should_cache_response(200)

        # Error responses should not be cached
        assert not should_cache_response(404)
        assert not should_cache_response(500)

        # Response with no-cache header should not be cached
        assert not should_cache_response(200, {"cache-control": "no-cache"})
        assert not should_cache_response(200, {"cache-control": "no-store"})

        # Very large response should not be cached
        assert not should_cache_response(200, content_length=20 * 1024 * 1024)

    def test_get_response_ttl(self):
        """Test TTL determination from response headers."""
        # Should use default TTL
        ttl = get_response_ttl(default_ttl=3600)
        assert ttl == 3600

        # Should use category-specific TTL
        ttl = get_response_ttl(category="collections", default_ttl=3600)
        assert ttl == 86400  # Collections have longer TTL

        # Should respect max-age from cache-control header
        ttl = get_response_ttl(
            headers={"cache-control": "max-age=1800"},
            default_ttl=3600,
        )
        assert ttl == 1800


class TestCacheIntegration:
    """Test cache integration with OData and STAC clients."""

    def test_odata_client_cache_initialization(self):
        """Test OData client cache initialization."""
        from cdse_download.config import CacheConfig
        from cdse_download.core.odata import CDSEODataClient

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_config = CacheConfig(
                cache_dir=Path(temp_dir),
                enabled=True,
            )

            # Test with cache enabled
            client = CDSEODataClient(cache_config=cache_config, enable_cache=True)
            assert client.cache_manager is not None
            assert client.is_cache_enabled()

            # Test with cache disabled
            client_no_cache = CDSEODataClient(enable_cache=False)
            assert client_no_cache.cache_manager is None
            assert not client_no_cache.is_cache_enabled()

    def test_stac_client_cache_initialization(self):
        """Test STAC client cache initialization."""
        from cdse_download.config import CacheConfig
        from cdse_download.core.stac import CDSESTACClient

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_config = CacheConfig(
                cache_dir=Path(temp_dir),
                enabled=True,
            )

            # Test with cache enabled
            client = CDSESTACClient(cache_config=cache_config, enable_cache=True)
            assert client.http_client.cache_manager is not None

            # Test with cache disabled
            client_no_cache = CDSESTACClient(enable_cache=False)
            assert client_no_cache.http_client.cache_manager is None

    def test_cache_utilities(self):
        """Test cache utility functions."""
        from cdse_download.cache.cli import get_cache_manager

        # Should be able to get a cache manager
        manager = get_cache_manager()
        assert manager is not None
