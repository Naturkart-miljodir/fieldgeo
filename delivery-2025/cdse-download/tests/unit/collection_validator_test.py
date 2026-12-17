"""Unit tests for collection validator fail-closed behavior."""

import pytest
from unittest.mock import AsyncMock, Mock, patch

from cdse_download.collections.validator import CollectionValidator, get_validator
from cdse_download.exceptions import CDSEError
from cdse_download.auth import CDSEAuth


class TestCollectionValidatorFailClosed:
    """Test collection validator fail-closed behavior."""

    def test_validate_collection_fail_closed_sync(self):
        """Test that validate_collection raises error when cache not initialized."""
        validator = CollectionValidator()

        # Ensure cache is not initialized
        assert not validator.is_cache_initialized()

        # Should raise CDSEError when cache not initialized
        with pytest.raises(CDSEError, match="Collections cache not initialized"):
            validator.validate_collection("sentinel-1-grd")

    def test_validate_collection_works_when_cache_initialized(self):
        """Test that validate_collection works when cache is initialized."""
        validator = CollectionValidator()

        # Manually initialize cache
        validator._cached_collections = {"sentinel-1-grd", "sentinel-2-l2a"}
        validator._cache_initialized = True

        # Should work now
        assert validator.validate_collection("sentinel-1-grd") is True
        assert validator.validate_collection("invalid-collection") is False

    @pytest.mark.asyncio
    async def test_validate_collection_async_with_auto_fetch_true(self):
        """Test validate_collection_async with auto_fetch=True."""
        validator = CollectionValidator()

        # Mock the fetch method
        with patch.object(
            validator, "fetch_available_collections", new_callable=AsyncMock
        ) as mock_fetch:
            mock_fetch.return_value = {"sentinel-1-grd", "sentinel-2-l2a"}

            # Mock the cache state after fetch
            async def mock_fetch_side_effect():
                validator._cached_collections = {"sentinel-1-grd", "sentinel-2-l2a"}
                validator._cache_initialized = True
                return validator._cached_collections

            mock_fetch.side_effect = mock_fetch_side_effect

            # Should auto-fetch and then validate
            result = await validator.validate_collection_async(
                "sentinel-1-grd", auto_fetch=True
            )
            assert result is True
            mock_fetch.assert_called_once()

    @pytest.mark.asyncio
    async def test_validate_collection_async_with_auto_fetch_false(self):
        """Test validate_collection_async with auto_fetch=False fails closed."""
        validator = CollectionValidator()

        # Ensure cache is not initialized
        assert not validator.is_cache_initialized()

        # Should raise CDSEError when auto_fetch=False and cache not initialized
        with pytest.raises(
            CDSEError, match="Collections cache not initialized and auto_fetch is False"
        ):
            await validator.validate_collection_async(
                "sentinel-1-grd", auto_fetch=False
            )

    def test_validate_multiple_collections_fail_closed(self):
        """Test that validate_multiple_collections raises error when cache not initialized."""
        validator = CollectionValidator()

        # Ensure cache is not initialized
        assert not validator.is_cache_initialized()

        # Should raise CDSEError when cache not initialized
        with pytest.raises(CDSEError, match="Collections cache not initialized"):
            validator.validate_multiple_collections(
                ["sentinel-1-grd", "sentinel-2-l2a"]
            )

    def test_validate_multiple_collections_works_when_cache_initialized(self):
        """Test that validate_multiple_collections works when cache is initialized."""
        validator = CollectionValidator()

        # Manually initialize cache
        validator._cached_collections = {"sentinel-1-grd", "sentinel-2-l2a"}
        validator._cache_initialized = True

        # Should work now
        results = validator.validate_multiple_collections(
            ["sentinel-1-grd", "invalid-collection"]
        )
        assert results["sentinel-1-grd"] is True
        assert results["invalid-collection"] is False

    @pytest.mark.asyncio
    async def test_validate_multiple_collections_async_with_auto_fetch_true(self):
        """Test validate_multiple_collections_async with auto_fetch=True."""
        validator = CollectionValidator()

        # Mock the fetch method
        with patch.object(
            validator, "fetch_available_collections", new_callable=AsyncMock
        ) as mock_fetch:
            mock_fetch.return_value = {"sentinel-1-grd", "sentinel-2-l2a"}

            # Mock the cache state after fetch
            async def mock_fetch_side_effect():
                validator._cached_collections = {"sentinel-1-grd", "sentinel-2-l2a"}
                validator._cache_initialized = True
                return validator._cached_collections

            mock_fetch.side_effect = mock_fetch_side_effect

            # Should auto-fetch and then validate
            results = await validator.validate_multiple_collections_async(
                ["sentinel-1-grd", "invalid"], auto_fetch=True
            )
            assert results["sentinel-1-grd"] is True
            assert results["invalid"] is False
            mock_fetch.assert_called_once()

    @pytest.mark.asyncio
    async def test_validate_multiple_collections_async_with_auto_fetch_false(self):
        """Test validate_multiple_collections_async with auto_fetch=False fails closed."""
        validator = CollectionValidator()

        # Ensure cache is not initialized
        assert not validator.is_cache_initialized()

        # Should raise CDSEError when auto_fetch=False and cache not initialized
        with pytest.raises(
            CDSEError, match="Collections cache not initialized and auto_fetch is False"
        ):
            await validator.validate_multiple_collections_async(
                ["sentinel-1-grd"], auto_fetch=False
            )

    def test_get_suggested_collections_fail_closed(self):
        """Test that get_suggested_collections raises error when cache not initialized."""
        validator = CollectionValidator()

        # Ensure cache is not initialized
        assert not validator.is_cache_initialized()

        # Should raise CDSEError when cache not initialized
        with pytest.raises(CDSEError, match="Collections cache not initialized"):
            validator.get_suggested_collections("sentinel")

    def test_get_suggested_collections_works_when_cache_initialized(self):
        """Test that get_suggested_collections works when cache is initialized."""
        validator = CollectionValidator()

        # Manually initialize cache
        validator._cached_collections = {
            "sentinel-1-grd",
            "sentinel-2-l2a",
            "landsat-8-l1",
        }
        validator._cache_initialized = True

        # Should work now
        suggestions = validator.get_suggested_collections("sentinel")
        assert "sentinel-1-grd" in suggestions
        assert "sentinel-2-l2a" in suggestions
        assert "landsat-8-l1" not in suggestions

    @pytest.mark.asyncio
    async def test_fetch_available_collections_network_error(self):
        """Test that fetch_available_collections raises CDSEError on network failure."""
        validator = CollectionValidator()

        # Mock the STAC client to raise an exception
        with patch.object(
            validator, "_get_stac_client", new_callable=AsyncMock
        ) as mock_get_client:
            mock_stac_client = Mock()
            mock_stac_client.get_collections = AsyncMock(
                side_effect=Exception("Network error")
            )
            mock_get_client.return_value = mock_stac_client

            # Should raise CDSEError when network fails
            with pytest.raises(CDSEError, match="Failed to fetch collections"):
                await validator.fetch_available_collections()

            # Cache should remain uninitialized
            assert not validator.is_cache_initialized()

    def test_clear_cache_resets_fail_closed_behavior(self):
        """Test that clearing cache returns to fail-closed behavior."""
        validator = CollectionValidator()

        # Initialize cache
        validator._cached_collections = {"sentinel-1-grd"}
        validator._cache_initialized = True

        # Should work when cache is initialized
        assert validator.validate_collection("sentinel-1-grd") is True

        # Clear cache
        validator.clear_cache()

        # Should fail closed again
        with pytest.raises(CDSEError, match="Collections cache not initialized"):
            validator.validate_collection("sentinel-1-grd")

    def test_global_validator_instance(self):
        """Test that global validator instance also fails closed."""
        # Clear any existing global instance
        import cdse_download.collections.validator as validator_module

        validator_module._validator = None

        validator = get_validator()

        # Should fail closed
        with pytest.raises(CDSEError, match="Collections cache not initialized"):
            validator.validate_collection("sentinel-1-grd")

    def test_validate_collection_sync_wrapper_fail_closed(self):
        """Test that synchronous wrapper also fails closed with auto_fetch=False."""
        validator = CollectionValidator()

        # Should raise CDSEError when auto_fetch=False and cache not initialized
        with pytest.raises(CDSEError):
            validator.validate_collection_sync("sentinel-1-grd", auto_fetch=False)

    def test_validate_multiple_collections_sync_wrapper_fail_closed(self):
        """Test that synchronous wrapper for multiple collections also fails closed."""
        validator = CollectionValidator()

        # Should raise CDSEError when auto_fetch=False and cache not initialized
        with pytest.raises(CDSEError):
            validator.validate_multiple_collections_sync(
                ["sentinel-1-grd"], auto_fetch=False
            )

    @pytest.mark.asyncio
    async def test_fetch_collections_success_enables_validation(self):
        """Test that successful fetch enables validation."""
        validator = CollectionValidator()

        # Mock successful fetch
        with patch.object(
            validator, "_get_stac_client", new_callable=AsyncMock
        ) as mock_get_client:
            mock_collection1 = Mock()
            mock_collection1.id = "sentinel-1-grd"
            mock_collection2 = Mock()
            mock_collection2.id = "sentinel-2-l2a"

            mock_collections_response = Mock()
            mock_collections_response.collections = [mock_collection1, mock_collection2]

            mock_stac_client = Mock()
            mock_stac_client.get_collections = AsyncMock(
                return_value=mock_collections_response
            )
            mock_get_client.return_value = mock_stac_client

            # Fetch collections
            collections = await validator.fetch_available_collections()

            # Should be initialized now
            assert validator.is_cache_initialized()
            assert collections == {"sentinel-1-grd", "sentinel-2-l2a"}

            # Validation should work now
            assert validator.validate_collection("sentinel-1-grd") is True
            assert validator.validate_collection("invalid") is False


class TestFailClosedErrorMessages:
    """Test that error messages are clear and informative."""

    def test_validate_collection_error_message_clarity(self):
        """Test that error message for validate_collection is clear."""
        validator = CollectionValidator()

        with pytest.raises(CDSEError) as exc_info:
            validator.validate_collection("test")

        error_msg = str(exc_info.value)
        assert "Collections cache not initialized" in error_msg
        assert "security measure" in error_msg
        assert "fetch_available_collections()" in error_msg
        assert "validate_collection_async() with auto_fetch=True" in error_msg

    @pytest.mark.asyncio
    async def test_validate_collection_async_error_message_clarity(self):
        """Test that error message for validate_collection_async is clear."""
        validator = CollectionValidator()

        with pytest.raises(CDSEError) as exc_info:
            await validator.validate_collection_async("test", auto_fetch=False)

        error_msg = str(exc_info.value)
        assert "Collections cache not initialized and auto_fetch is False" in error_msg
        assert "set auto_fetch=True" in error_msg
        assert "fetch_available_collections()" in error_msg

    def test_get_suggested_collections_error_message_clarity(self):
        """Test that error message for get_suggested_collections is clear."""
        validator = CollectionValidator()

        with pytest.raises(CDSEError) as exc_info:
            validator.get_suggested_collections("test")

        error_msg = str(exc_info.value)
        assert "Collections cache not initialized" in error_msg
        assert "security measure" in error_msg
        assert "fetch_available_collections()" in error_msg


if __name__ == "__main__":
    pytest.main([__file__])
