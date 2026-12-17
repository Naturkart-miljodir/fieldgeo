"""Error handling test utilities."""

import pytest
from unittest.mock import patch, AsyncMock

from cdse_download.exceptions import (
    CDSEAuthenticationError,
    CDSEError,
    CDSESTACError,
    CDSEServiceUnavailableError,
    CDSEValidationError,
)


class ErrorTestMixin:
    """Mixin class for error handling tests."""

    @pytest.mark.asyncio
    async def test_authentication_error_handling(self, handler):
        """Test handling of authentication errors."""
        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEAuthenticationError("Auth failed"),
            ),
            pytest.raises(CDSEAuthenticationError),
        ):
            await handler.search_products()

    @pytest.mark.asyncio
    async def test_network_error_handling(self, handler):
        """Test handling of network errors."""
        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSESTACError("Network error"),
            ),
            pytest.raises(CDSESTACError),
        ):
            await handler.search_products()

    @pytest.mark.asyncio
    async def test_service_unavailable_handling(self, handler):
        """Test handling of service unavailable errors."""
        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEServiceUnavailableError("Service down"),
            ),
            pytest.raises(CDSEServiceUnavailableError),
        ):
            await handler.search_products()

    @pytest.mark.asyncio
    async def test_validation_error_handling(self, handler):
        """Test handling of validation errors."""
        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEValidationError("Validation failed"),
            ),
            pytest.raises(CDSEValidationError),
        ):
            await handler.search_products()


def create_error_test_cases():
    """Create common error test cases."""
    return [
        (CDSEAuthenticationError, "Authentication failed"),
        (CDSESTACError, "STAC API error"),
        (CDSEServiceUnavailableError, "Service unavailable"),
        (CDSEValidationError, "Validation error"),
        (CDSEError, "General CDSE error"),
    ]


def assert_error_handling(handler, error_class, error_message):
    """Assert that error handling works correctly."""
    with patch.object(
        handler.stac_client,
        "search_items",
        side_effect=error_class(error_message),
    ):
        with pytest.raises(error_class, match=error_message):
            handler.search_products()


async def assert_async_error_handling(handler, error_class, error_message):
    """Assert that async error handling works correctly."""
    with patch.object(
        handler.stac_client,
        "search_items",
        side_effect=error_class(error_message),
    ):
        with pytest.raises(error_class, match=error_message):
            await handler.search_products()


def create_mock_empty_response():
    """Create a mock empty response for testing."""
    from cdse_download.models.stac import STACItemCollection

    return STACItemCollection(
        type="FeatureCollection",
        features=[],
        links=[],
        context={},
    )


def create_mock_error_response(
    status_code: int = 500, message: str = "Internal Server Error"
):
    """Create a mock error response."""
    from unittest.mock import Mock

    response = Mock()
    response.status_code = status_code
    response.text = message
    response.json.return_value = {"error": message}
    return response
