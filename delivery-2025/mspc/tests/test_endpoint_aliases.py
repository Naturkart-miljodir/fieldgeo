"""Tests for endpoint alias resolution."""

import pytest
import click
from unittest.mock import patch
from mspc.endpoint_aliases import (
    resolve_endpoint,
    ENDPOINT_ALIASES,
    ENDPOINT_DESCRIPTIONS,
    AUTH_REQUIRED_ENDPOINTS,
    DEFAULT_ENDPOINT,
)


class TestEndpointAliases:
    """Test endpoint alias resolution functionality."""

    def test_resolve_default_endpoint(self):
        """Test that None resolves to default endpoint."""
        result = resolve_endpoint(None)
        expected = ENDPOINT_ALIASES[DEFAULT_ENDPOINT]
        assert result == expected

    def test_resolve_empty_endpoint(self):
        """Test that empty string resolves to default endpoint."""
        result = resolve_endpoint("")
        expected = ENDPOINT_ALIASES[DEFAULT_ENDPOINT]
        assert result == expected

    def test_resolve_case_insensitive(self):
        """Test case-insensitive alias resolution."""
        # Test uppercase
        assert resolve_endpoint("MSPC") == ENDPOINT_ALIASES["mspc"]
        assert resolve_endpoint("GEE") == ENDPOINT_ALIASES["gee"]

        # Test mixed case
        assert resolve_endpoint("Microsoft") == ENDPOINT_ALIASES["microsoft"]
        assert resolve_endpoint("Google") == ENDPOINT_ALIASES["google"]

    def test_resolve_all_aliases(self):
        """Test that all defined aliases resolve correctly."""
        for alias in ENDPOINT_ALIASES:
            result = resolve_endpoint(alias)
            assert result == ENDPOINT_ALIASES[alias]

    def test_url_passthrough(self):
        """Test that full URLs are returned as-is."""
        test_url = "https://custom.stac.endpoint/api/v1"
        assert resolve_endpoint(test_url) == test_url

        # Test http URLs too
        http_url = "http://test.endpoint.com/stac"
        assert resolve_endpoint(http_url) == http_url

    def test_url_with_colon_passthrough(self):
        """Test that strings containing :// are treated as URLs."""
        test_url = "file://local/path"
        assert resolve_endpoint(test_url) == test_url

    @patch("mspc.endpoint_aliases.logger")
    def test_auth_warning(self, mock_logger):
        """Test that endpoints requiring auth show warning."""
        # Test CDSE endpoint
        resolve_endpoint("cdse")
        mock_logger.warning.assert_called_with(
            "Endpoint 'cdse' requires authentication"
        )

        # Test E84 endpoint
        mock_logger.warning.reset_mock()
        resolve_endpoint("e84")
        mock_logger.warning.assert_called_with("Endpoint 'e84' requires authentication")

    def test_invalid_alias_error(self):
        """Test that invalid aliases raise helpful error."""
        with pytest.raises(click.ClickException) as exc_info:
            resolve_endpoint("invalid-alias")

        error_message = str(exc_info.value)

        # Check error message contains helpful information
        assert "Unknown endpoint alias 'invalid-alias'" in error_message
        assert "Valid endpoint aliases:" in error_message

        # Check that all unique aliases are shown
        for alias in ENDPOINT_ALIASES:
            if alias == "mspc":  # First occurrence of this URL
                assert alias in error_message

        # Check that descriptions are included
        assert "Microsoft Planetary Computer" in error_message

        # Check that help text is included
        assert "You can also provide a full STAC endpoint URL" in error_message

    def test_endpoint_descriptions_complete(self):
        """Test that all aliases have descriptions."""
        for alias in ENDPOINT_ALIASES:
            assert alias in ENDPOINT_DESCRIPTIONS
            assert ENDPOINT_DESCRIPTIONS[alias]  # Not empty

    def test_auth_endpoints_valid(self):
        """Test that auth required endpoints are valid URLs in aliases."""
        for auth_url in AUTH_REQUIRED_ENDPOINTS:
            # Check that this URL exists in our aliases
            found = False
            for alias_url in ENDPOINT_ALIASES.values():
                if alias_url == auth_url:
                    found = True
                    break
            assert found, f"Auth required URL {auth_url} not found in aliases"

    def test_no_duplicate_descriptions_for_same_url(self):
        """Test that error message doesn't show duplicates for same URL."""
        with pytest.raises(click.ClickException) as exc_info:
            resolve_endpoint("invalid")

        error_message = str(exc_info.value)

        # Count occurrences of Microsoft Planetary Computer
        mpc_count = error_message.count("Microsoft Planetary Computer")
        assert mpc_count == 1, "Should only show one line per unique URL"

    def test_default_endpoint_exists(self):
        """Test that default endpoint is valid."""
        assert DEFAULT_ENDPOINT in ENDPOINT_ALIASES
        assert ENDPOINT_ALIASES[DEFAULT_ENDPOINT]  # Not empty
