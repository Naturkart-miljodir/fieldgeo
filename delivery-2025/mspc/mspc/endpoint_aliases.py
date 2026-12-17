"""Endpoint alias resolution for MSPC CLI."""

import click
from loguru import logger

ENDPOINT_ALIASES = {
    "mspc": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "microsoft": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "gee": "https://earthengine-stac.storage.googleapis.com/catalog/catalog.json",
    "google": "https://earthengine-stac.storage.googleapis.com/catalog/catalog.json",
    "landsat": "https://landsatlook.usgs.gov/stac-server",
    "cmr": "https://cmr.earthdata.nasa.gov/stac/",
    "digital-earth-africa": "https://explorer.digitalearth.africa/stac",
    "capella": "https://capella-open-data.s3.us-west-2.amazonaws.com/stac/catalog.json",
    "maxar-open": "https://maxar-opendata.s3.amazonaws.com/events/catalog.json",
    "cdse": "https://catalogue.dataspace.copernicus.eu/stac",
    "e84": "https://earth-search.aws.element84.com/v1/",
}

ENDPOINT_DESCRIPTIONS = {
    "mspc": "Microsoft Planetary Computer (default)",
    "microsoft": "Microsoft Planetary Computer",
    "gee": "Google Earth Engine STAC Catalog",
    "google": "Google Earth Engine STAC Catalog",
    "landsat": "USGS Landsat Collection 2",
    "cmr": "NASA Common Metadata Repository STAC",
    "digital-earth-africa": "Digital Earth Africa Satellite Data",
    "capella": "Capella Space Open SAR Data",
    "maxar-open": "Maxar Open Data (disaster response)",
    "cdse": "Copernicus Data Space Ecosystem (requires login)",
    "e84": "Element 84 Earth Search (requires login)",
}

AUTH_REQUIRED_ENDPOINTS = {
    "https://catalogue.dataspace.copernicus.eu/stac",
    "https://earth-search.aws.element84.com/v1/",
}

DEFAULT_ENDPOINT = "mspc"


def resolve_endpoint(endpoint: str | None) -> str:
    """Resolve endpoint alias to full URL.

    Args:
        endpoint: Alias, full URL, or None (defaults to 'mspc')

    Returns:
        Full endpoint URL

    Raises:
        click.ClickException: If alias not found (with helpful message showing all options)
    """
    if not endpoint:
        endpoint = DEFAULT_ENDPOINT

    # If it looks like a URL, return as-is
    if "://" in endpoint or endpoint.startswith("http"):
        return endpoint

    # Convert to lowercase for case-insensitive matching
    alias = endpoint.lower()

    if alias in ENDPOINT_ALIASES:
        resolved = ENDPOINT_ALIASES[alias]
        if resolved in AUTH_REQUIRED_ENDPOINTS:
            logger.warning(f"Endpoint '{endpoint}' requires authentication")
        return resolved

    # Build error message with all valid options
    error_lines = [f"Unknown endpoint alias '{endpoint}'.", ""]
    error_lines.append("Valid endpoint aliases:")

    # Show unique aliases, preserving order and avoiding duplicates based on URL
    seen_urls = set()
    for alias in ENDPOINT_ALIASES:
        url = ENDPOINT_ALIASES[alias]
        desc = ENDPOINT_DESCRIPTIONS[alias]
        if url not in seen_urls:
            error_lines.append(f"  {alias:<20} - {desc}")
            seen_urls.add(url)

    error_lines.append("")
    error_lines.append(
        "You can also provide a full STAC endpoint URL starting with https://"
    )

    raise click.ClickException("\n".join(error_lines))
