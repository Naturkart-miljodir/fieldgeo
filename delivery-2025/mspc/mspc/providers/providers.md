# Adding New STAC Providers

This document explains how to add support for new STAC API providers to the MSPC system.

## Overview

The provider system allows MSPC to work with different STAC APIs that may have different authentication requirements or URL signing mechanisms. Currently supported:

- **Microsoft Planetary Computer**: Requires SAS token signing for asset downloads
- **Generic STAC**: Public APIs like USGS Astrogeology that need no authentication

## Steps to Add a New Provider

### 1. Create Provider Class

Create a new file in `mspc/providers/` named after your provider (e.g., `earth_search.py`):

```python
"""Earth Search AWS provider."""

from typing import Any
from mspc.providers.base import StacProvider


class EarthSearchProvider(StacProvider):
    """Provider for Element 84 Earth Search on AWS."""

    def sign_items(self, items: Any) -> Any:
        # Add requester-pays handling or other auth logic
        return items

    def get_default_endpoint(self) -> str:
        return "https://earth-search.aws.element84.com/v1"

    def get_name(self) -> str:
        return "Element 84 Earth Search"
```

### 2. Implement Required Methods

All providers must inherit from `StacProvider` and implement:

- **`sign_items(items)`**: Handle authentication/signing for asset downloads
  - For public APIs: return items unchanged (no-op)
  - For authenticated APIs: modify item URLs or add headers
- **`get_default_endpoint()`**: Return the provider's STAC API endpoint URL
- **`get_name()`**: Return a human-readable provider name

### 3. Add Provider Detection

Update `mspc/client.py` in the `MspcClient.__init__()` method to detect your provider:

```python
def __init__(self, endpoint: str | None = None):
    self.endpoint = endpoint or self.DEFAULT_ENDPOINT

    # Auto-detect provider based on endpoint
    if "planetarycomputer.microsoft.com" in self.endpoint:
        self.provider = PlanetaryComputerProvider()
    elif "earth-search.aws.element84.com" in self.endpoint:
        from mspc.providers.earth_search import EarthSearchProvider

        self.provider = EarthSearchProvider()
    else:
        # Default to generic for unknown endpoints
        self.provider = GenericProvider(self.endpoint)
```

### 4. Update Imports

Add your provider to `mspc/providers/__init__.py`:

```python
from mspc.providers.earth_search import EarthSearchProvider

__all__ = [..., "EarthSearchProvider"]
```

### 5. Add Tests

Create integration tests in `tests/integration/test_<provider>.py`:

- Test provider detection
- Test search/query operations
- Test authentication/signing behavior
- Test small download (single asset, small file)

## Example Providers to Implement

### AWS Earth Search (Requester Pays)

- **Endpoint**: https://earth-search.aws.element84.com/v1
- **Auth**: AWS requester-pays buckets
- **Special handling**: Set `requester_pays=True` in requests
- **Collections**: landsat-c2l2-sr, sentinel-2-l2a

### USGS Landsat (Token Auth)

- **Endpoint**: https://landsatlook.usgs.gov/stac-server
- **Auth**: USGS EROS login required
- **Special handling**: Bearer token in Authorization header
- **Collections**: landsat-c2l1, landsat-c2l2-sr

### ESA Copernicus (OAuth)

- **Endpoint**: https://catalogue.dataspace.copernicus.eu/stac/
- **Auth**: OAuth2 flow
- **Special handling**: Access token refresh
- **Collections**: sentinel-1-grd, sentinel-2-l2a

## Testing Guidelines

When adding a new provider:

1. **Keep tests small**: Use 1-week date ranges, single points, 1 asset downloads
1. **Use real endpoints**: Test against actual STAC APIs (marked `@pytest.mark.integration`)
1. **Test auth behavior**: Verify that signing/authentication works correctly
1. **Handle failures gracefully**: Check for data availability before testing downloads

## Authentication Patterns

Common authentication patterns to support:

- **No auth** (Generic): Public data, no changes needed
- **SAS tokens** (Microsoft): Sign URLs with shared access signatures
- **Bearer tokens**: Add `Authorization: Bearer <token>` header
- **API keys**: Add API key to headers or query parameters
- **OAuth**: Handle token refresh and authorization flows
- **Requester pays**: Set billing information in requests
